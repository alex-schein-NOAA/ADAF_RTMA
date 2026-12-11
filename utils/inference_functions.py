import os
import numpy as np
import pandas as pd
import torch
import xarray as xr
import matplotlib.pyplot as plt
import argparse
import datetime as dt
import hdf5plugin

from utils.misc_functions import *
from utils.YParams import *

##################


# ============================================================================
# HELPER FUNCTIONS & CHECKPOINT LOADING
# ============================================================================

def load_checkpoint_weights(model, checkpoint_file, map_device):
    """Loads model weights, iteratively stripping 'module.' and '_orig_mod.' prefixes,
    and filtering out resolution-dependent 'attn_mask' buffers.
    """
    ck = torch.load(checkpoint_file, map_location=map_device)
    state = ck.get("model_state", ck.get("state_dict"))
    if state is None:
        raise KeyError("Checkpoint does not contain 'model_state' or 'state_dict'.")

    def _strip(k):
        changed = True
        while changed:
            changed = False
            for pre in ("_orig_mod.", "module."):
                if k.startswith(pre):
                    k = k[len(pre):]
                    changed = True
        return k

    #Filter out 'attn_mask' entries alongside key stripping
    clean_state = {
        _strip(key): val 
        for key, val in state.items() 
        if "attn_mask" not in key
    }

    # Set strict=False to allow skipping filtered attention masks
    missing, unexpected = model.load_state_dict(clean_state, strict=False)
    return ck, missing, unexpected


def load_stats(stats_path, var_names):
    """Extracts min and max values for specified variables from stats.csv."""
    stats_df = pd.read_csv(stats_path).set_index("variable")
    vmin = np.array([stats_df.loc[v, "min"] for v in var_names], dtype=np.float32)
    vmax = np.array([stats_df.loc[v, "max"] for v in var_names], dtype=np.float32)
    return vmin, vmax


def reverse_norm(arr, vmin, vmax, channel_axis=0):
    """Reverses min-max normalization from [-1, 1] back to physical units."""
    arr = np.asarray(arr, dtype=np.float32)
    vmin = np.asarray(vmin, dtype=np.float32).reshape(-1)
    vmax = np.asarray(vmax, dtype=np.float32).reshape(-1)

    if channel_axis < 0:
        channel_axis = arr.ndim + channel_axis

    if arr.shape[channel_axis] != vmin.size:
        raise ValueError(
            f"Channel mismatch: axis {channel_axis} has {arr.shape[channel_axis]} channels "
            f"but stats vector has {vmin.size}."
        )

    reshape = [1] * arr.ndim
    reshape[channel_axis] = vmin.size
    vmin_b = vmin.reshape(reshape)
    vmax_b = vmax.reshape(reshape)
    return (arr + 1.0) * (vmax_b - vmin_b) / 2.0 + vmin_b


# ============================================================================
# DATA PREPARATION & MODEL INFERENCE
# ============================================================================

def insert_fake_stations(obs, station_mask, inp_pred, p, stats_path, fake_stations, fake_station_hours=None):
    """Writes fake station observations into obs (n_vars, n_hours, H, W; normalized, modified in place) and marks them in
    station_mask (H, W bool, modified in place). Returns a report (list of dicts) in physical file units (t degC, q kg/kg,
    winds m/s).

    fake_stations = [{"y": int, "x": int, "offsets": {"t": +1.0, ...}}]: at that pixel EVERY observed variable is set to the
    RTMA background (inp_pred, the first guess of the analysis hour, de-normalized) plus offsets.get(var, 0), then normalized with
    the station-obs stats (sta_<var>) and clipped to [-1, 1] like the dataset builder; so a station without an offset for a
    variable reports the background for it and the station is present in all variables, as a real one must be. The same value is
    used at every hour of fake_station_hours (0 = analysis hour, 1, 2 = earlier; default all), since only the analysis-hour
    background exists. An existing real station at the pixel is overwritten (flagged in the report).
    """
    n_hours = obs.shape[1]
    hours = list(range(n_hours) if fake_station_hours is None else fake_station_hours)
    if any(not isinstance(h, int) or h < 0 or h >= n_hours for h in hours):
        raise ValueError(f"fake_station_hours must contain integers from 0 to {n_hours - 1}")
    pred_names, obs_names = list(p.inp_pred_vars), list(p.inp_obs_vars)
    short_names = [name.removeprefix("sta_") for name in obs_names]
    seen = set()
    report = []
    for spec in fake_stations:
        y, x, offsets = int(spec["y"]), int(spec["x"]), dict(spec.get("offsets", {}))
        if (y, x) in seen:
            raise ValueError(f"Fake station ({y}, {x}) is given twice.")
        seen.add((y, x))
        if not (0 <= y < obs.shape[2] and 0 <= x < obs.shape[3]):
            raise ValueError(f"Fake station ({y}, {x}) is outside the {obs.shape[2]}x{obs.shape[3]} grid.")
        unknown = set(offsets) - set(short_names)
        if unknown:
            raise ValueError(f"Unknown fake station variable(s) {sorted(unknown)}; expected some of {short_names}.")
        entry = {"y": y, "x": x, "replaced_real_station": bool(station_mask[y, x]), "vars": {}}
        for c, (obs_name, short) in enumerate(zip(obs_names, short_names)):
            ges_name = f"rtma_ges_{short}"
            ges_min, ges_max = load_stats(stats_path, [ges_name])
            obs_min, obs_max = load_stats(stats_path, [obs_name])
            background = float((inp_pred[pred_names.index(ges_name), y, x] + 1.0) * (ges_max[0] - ges_min[0]) / 2.0 + ges_min[0])
            if not np.isfinite(background):
                raise ValueError(f"RTMA background is not finite at fake station ({y}, {x}) for {short}.")
            value = background + float(offsets.get(short, 0.0))
            raw_norm = 2.0 * (value - obs_min[0]) / (obs_max[0] - obs_min[0]) - 1.0
            norm = float(np.clip(raw_norm, -1.0, 1.0))
            for hour in hours:
                obs[c, -(hour + 1), y, x] = norm
            entry["vars"][short] = {"background": background, "offset": float(offsets.get(short, 0.0)), "value": value,
                                    "norm": norm, "clipped": norm != raw_norm}
        station_mask[y, x] = True
        entry["hours"] = hours
        report.append(entry)
    return report


def insert_station_obs(obs, station_mask, stations, p, stats_path):
    """Writes real station observations into obs (n_vars, n_hours, H, W; normalized, modified in place) and marks them in
    station_mask (H, W bool, modified in place). A station already on the pixel is OVERWRITTEN at every hour of the window.

    stations = [{"y", "x", "values": {var: array of n_hours physical values, oldest hour first}}] with var in t, q, u10, v10
    (t degC, q kg/kg, winds m/s: the units of the dataset's sta_<var> before normalization). Values are normalized with the
    sta_<var> stats and clipped to [-1, 1] like the dataset builder. Returns a list of {"y", "x", "replaced_real_station"}.
    """
    obs_names = list(p.inp_obs_vars)
    short_names = [name.removeprefix("sta_") for name in obs_names]
    vmin, vmax = load_stats(stats_path, obs_names)
    n_hours = obs.shape[1]
    report, seen = [], set()
    for station in stations:
        y, x = int(station["y"]), int(station["x"])
        if (y, x) in seen:
            raise ValueError(f"Two inserted stations share the pixel ({y}, {x}).")
        seen.add((y, x))
        for c, short in enumerate(short_names):
            values = np.asarray(station["values"][short], dtype=np.float64)
            if values.shape != (n_hours,) or not np.isfinite(values).all():
                raise ValueError(f"Station ({y}, {x}): {short} needs {n_hours} finite values, got {values}.")
            obs[c, :, y, x] = np.clip(2.0 * (values - vmin[c]) / (vmax[c] - vmin[c]) - 1.0, -1.0, 1.0)
        report.append({"y": y, "x": x, "replaced_real_station": bool(station_mask[y, x])})
        station_mask[y, x] = True
    return report


class MesonetInputs:
    """Oklahoma Mesonet stations as model input, from the table made by stats_mesonet_eval.py --build_inputs.

    stations_for(hour) gives the stations to add for an analysis hour: those whose report passes the QC (all four variables within
    MESONET_QC_THRESHOLDS of the RTMA analysis of that hour, and inside the dataset builder's physical ranges; see
    stats_functions.mesonet_input_usable) at the analysis hour and at the n_hours-1 hours before it, in the format of
    insert_station_obs.
    """

    def __init__(self, path, n_hours=3):
        from utils.stats_functions import mesonet_input_complete, mesonet_input_usable

        ds = xr.load_dataset(path)
        times = pd.to_datetime(ds["time"].values).to_pydatetime()
        if not all((b - a) == dt.timedelta(hours=1) for a, b in zip(times[:-1], times[1:])):
            raise ValueError(f"{path}: the table hours must be consecutive.")
        self.path, self.n_hours = path, n_hours
        self.variables = [str(v) for v in ds["var"].values]
        self.index = {t: i for i, t in enumerate(times)}
        self.y, self.x = ds["pixel_y"].values.astype(int), ds["pixel_x"].values.astype(int)
        self.station = [str(s) for s in ds["station"].values]
        self.obs = ds["obs"].values.astype(np.float64)
        usable, _ = mesonet_input_usable(ds)
        self.complete = mesonet_input_complete(usable, n_hours)

    def stations_for(self, hour):
        t = self.index.get(hour)
        if t is None or t < self.n_hours - 1:
            return []
        window = slice(t - self.n_hours + 1, t + 1)  # oldest hour first, like the obs window of the model input
        return [{"y": self.y[s], "x": self.x[s], "station": self.station[s],
                 "values": {var: self.obs[window, s, v] for v, var in enumerate(self.variables)}}
                for s in np.flatnonzero(self.complete[t])]


def build_model_input_from_netcdf(nc_file, p, deny_goes_channels=None, deny_goes_hours=None,
                                  deny_station=None, deny_station_hours=None, only_station=None,
                                  fake_stations=None, fake_station_hours=None, stats_path=None, obs_stations=None):
    """Loads NetCDF inputs matching train/serve pipeline transformations.
    deny_goes_channels selects channels to zero (e.g. ["goes_channel_02","goes_channel_07"]); 
    deny_goes_hours selects hours to deny (0 = most recent, then 1, then 2 (oldest)). Should be provided as a list (e.g. [2]). If omitted, all hours are zeroed.
    deny_station = (y, x) removes that station from the model input only (targets and obs_norm keep it);
    deny_station_hours uses the same hour convention as deny_goes_hours (default: all hours).
    only_station = (y, x) removes every OTHER station from the model input, at all hours (zero = no station in the
    input channels, which is how absent stations are represented); targets and obs_norm are untouched. It is applied
    before deny_station, so only_station + deny_station leaves no stations at the denied hours.
    fake_stations / fake_station_hours / stats_path (required with fake_stations): insert fake stations, see
    insert_fake_stations. They are added to the observations before holdout / only_station / deny_station are applied, so they
    behave like real stations (aux["fake_station_report"] lists them).
    obs_stations (list from MesonetInputs.stations_for; needs stats_path): real stations added to the input, overwriting a station
    already on the pixel (see insert_station_obs); aux["obs_stations_report"] lists them.
    """
    
    ds = xr.open_dataset(nc_file, engine="netcdf4")

    try:
        H = p.img_size_y
        W = p.img_size_x

        lon = np.array(ds.coords["lon"].values)
        lat = np.array(ds.coords["lat"].values)

        # Topo
        topo = ds[["z"]].to_array().to_numpy()

        # Background prediction input (formerly HRRR)
        inp_pred = ds[p.inp_pred_vars].to_array().to_numpy()
        inp_pred = np.squeeze(inp_pred)

        # Observations
        obs = ds[p.inp_obs_vars].to_array().to_numpy()[:, -p.obs_time_window:, :]

        # Satellite Data (4 bands x 3 time steps -> 12 channels); none for no-GOES models (inp_sat_vars is empty)
        sat_window = getattr(p, "obs_time_window", 3)
        if len(p.inp_sat_vars) > 0:
            sat = ds[p.inp_sat_vars].to_array().to_numpy()[:, -sat_window:, :]
        else:
            sat = np.zeros((0, sat_window, H, W), dtype=np.float32)

        if deny_goes_channels:
            channel_names = list(p.inp_sat_vars)
            unknown = set(deny_goes_channels) - set(channel_names)
            if unknown:
                raise ValueError(f"Unknown satellite channels: {sorted(unknown)}")

            hours = (
                range(sat.shape[1])
                if deny_goes_hours is None
                else deny_goes_hours
            )
            hours = list(hours)
            if any(not isinstance(hour, int) or hour < 0 or hour >= sat.shape[1]
                for hour in hours):
                raise ValueError(
                    f"deny_goes_hours must contain integers from 0 to {sat.shape[1] - 1}"
                )

            for channel in deny_goes_channels:
                channel_idx = channel_names.index(channel)
                for hour in hours:
                    sat[channel_idx, -(hour + 1), :, :] = 0

        inp_sat = sat.reshape((-1, H, W))

        # obs_mask (data prep): all variables present at every hour of the window; zeros there (e.g. calm wind) are valid obs
        station_mask = ds["obs_mask"].to_numpy().astype(bool)
        fake_station_report = []
        obs_stations_report = []
        if obs_stations:
            if stats_path is None:
                raise ValueError("stats_path is required to insert stations.")
            obs = obs.copy()
            obs_stations_report = insert_station_obs(obs, station_mask, obs_stations, p, stats_path)
        if fake_stations:
            if stats_path is None:
                raise ValueError("stats_path is required to insert fake stations.")
            obs = obs.copy()
            fake_station_report = insert_fake_stations(obs, station_mask, inp_pred, p, stats_path, fake_stations,
                                                       fake_station_hours)
        obs_presence_mask = np.broadcast_to(station_mask, obs.shape[1:]).astype(np.uint8)
        obs_tar = obs[:, -1]
        obs_tar_mask = np.broadcast_to(station_mask, obs_tar.shape).astype(np.float32)

        # Hold-out mask generation matching training dataloader
        if p.hold_out_obs:
            obs_idx = np.flatnonzero(station_mask.ravel())
            hold_out_num = int(len(obs_idx) * p.hold_out_obs_ratio)

            if p.obs_mask_seed is None or p.obs_mask_seed < 0:
                rng = np.random.default_rng()
            else:
                digits = "".join(c for c in os.path.basename(nc_file) if c.isdigit())
                rng = np.random.default_rng([int(p.obs_mask_seed), int(digits or 0)])

            hold_out_idx = rng.choice(obs_idx, size=hold_out_num, replace=False)

            obs_mask = np.zeros(H * W, dtype=np.float32)
            obs_mask[hold_out_idx] = 1.0
            obs_mask = obs_mask.reshape(H, W)

            inp_obs = obs * (1.0 - obs_mask)
        else:
            inp_obs = obs.copy()
            obs_mask = np.zeros((H, W), dtype=np.float32)

        if only_station is not None:
            only_y, only_x = only_station
            if not station_mask[only_y, only_x]:
                raise ValueError(f"only_station {tuple(only_station)} is not in obs_mask of {nc_file}.")
            kept = inp_obs[:, :, only_y, only_x].copy()
            inp_obs[:] = 0
            inp_obs[:, :, only_y, only_x] = kept

        if deny_station is not None:
            hours = list(range(obs.shape[1]) if deny_station_hours is None else deny_station_hours)
            if any(not isinstance(hour, int) or hour < 0 or hour >= obs.shape[1] for hour in hours):
                raise ValueError(f"deny_station_hours must contain integers from 0 to {obs.shape[1] - 1}")
            station_y, station_x = deny_station
            for hour in hours:
                inp_obs[:, -(hour + 1), station_y, station_x] = 0
        inp_obs = inp_obs.reshape((-1, H, W))

        # Targets (Normalized space)
        field_tar = ds[p.field_tar_vars].to_array().to_numpy()[:, :H, :W]

        field_obs_tar = field_tar.copy()
        field_obs_tar[obs_tar_mask == 1] = 0
        field_obs_tar += obs_tar

        # Target residual in normalized space if model learns residual
        if p.learn_residual:
            field_tar_res = field_tar - inp_pred
            obs_tar_res = obs_tar - inp_pred
            field_obs_tar_res = field_obs_tar - inp_pred
        else:
            field_tar_res = field_tar
            obs_tar_res = obs_tar
            field_obs_tar_res = field_obs_tar

        # Concatenate in training channel order: [inp_pred, inp_obs, inp_sat, topo]
        inp = np.concatenate((inp_pred, inp_obs, inp_sat, topo), axis=0).astype(np.float32)

        aux = {
            "lat": lat,
            "lon": lon,
            "inp_pred": inp_pred.astype(np.float32),
            "inp_obs": inp_obs.astype(np.float32),
            "inp_sat": inp_sat.astype(np.float32),
            "topo": topo.astype(np.float32),
            "target_field_norm": field_tar.astype(np.float32),
            "target_field_res_norm": field_tar_res.astype(np.float32),
            "target_obs_res_norm": obs_tar_res.astype(np.float32),
            "target_field_obs_res_norm": field_obs_tar_res.astype(np.float32),
            "obs_tar_mask": obs_tar_mask.astype(np.float32),
            "obs_mask": obs_mask.astype(np.float32),
            "obs_presence_mask": obs_presence_mask,
            # station obs before random holdout; station locations are obs_presence_mask, not obs != 0
            "obs_norm": obs.astype(np.float32),
            "fake_station_report": fake_station_report,
            "obs_stations_report": obs_stations_report,
        }
        return inp, aux
    finally:
        ds.close()


def run_model_inference(model, nc_path, params, stats_path, device, deny_goes_channels=None, deny_goes_hours=None,
                        deny_station=None, deny_station_hours=None, only_station=None,
                        fake_stations=None, fake_station_hours=None):
    """Runs model inference on a NetCDF file, detects fill values and sets outside/padding 
    regions to NaN, unnormalizes outputs correctly, and returns a packaged dictionary of results.
    fake_stations / fake_station_hours insert fake stations (see insert_fake_stations); the report comes back as
    results["fake_station_report"].
    """
    # 1. Load data
    inp_np, aux = build_model_input_from_netcdf(nc_path, params, deny_goes_channels=deny_goes_channels, deny_goes_hours=deny_goes_hours,
                                                deny_station=deny_station, deny_station_hours=deny_station_hours,
                                                only_station=only_station, fake_stations=fake_stations,
                                                fake_station_hours=fake_station_hours, stats_path=stats_path)
    inp_tensor = torch.from_numpy(inp_np).unsqueeze(0).to(device)

    # 2. Inference
    model.eval()
    with torch.no_grad():
        pred_tensor = model(inp_tensor)

    pred_norm = pred_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)

    # 3. Load Stats for Unnormalization
    rtma_anl_vmin, rtma_anl_vmax = load_stats(stats_path, params.field_tar_vars)
    pred_input_vmin, pred_input_vmax = load_stats(stats_path, params.inp_pred_vars)

    inp_pred_norm = aux["inp_pred"].copy()

    # 4. Analysis Reconstruction (in Normalized Space)
    if params.learn_residual:
        pred_analysis_norm = pred_norm + inp_pred_norm
        target_analysis_norm = aux["target_field_res_norm"] + inp_pred_norm
    else:
        pred_analysis_norm = pred_norm
        target_analysis_norm = aux["target_field_res_norm"]

    # 5. Reverse Normalization to Physical Units
    inp_pred_unnorm = reverse_norm(inp_pred_norm, pred_input_vmin, pred_input_vmax, channel_axis=0)
    pred_analysis_unnorm = reverse_norm(pred_analysis_norm, rtma_anl_vmin, rtma_anl_vmax, channel_axis=0)
    target_analysis_unnorm = reverse_norm(target_analysis_norm, rtma_anl_vmin, rtma_anl_vmax, channel_axis=0)

    # Physical residual (innovation) = Analysis - Background Prediction
    pred_residual_unnorm = pred_analysis_unnorm - inp_pred_unnorm
    target_residual_unnorm = target_analysis_unnorm - inp_pred_unnorm

    # 6. Channel maps and result packaging
    output_channel_names = [
        f"output_{v.split('rtma_anl_', 1)[1]}" if v.startswith("rtma_anl_") else f"output_{v}"
        for v in params.field_tar_vars
    ]

    if "output_q" in output_channel_names:
        q_idx = output_channel_names.index("output_q")
        for output_array in (
            pred_analysis_unnorm,
            target_analysis_unnorm,
            pred_residual_unnorm,
            target_residual_unnorm,
        ):
            output_array[q_idx] *= 1000.0

    channel_maps = {
        "input_pred": {i: v for i, v in enumerate(params.inp_pred_vars)},
        "input_obs": {i: v for i, v in enumerate(params.inp_obs_vars)},
        "input_sat": {i: v for i, v in enumerate(getattr(params, "inp_sat_vars", []))},
        "output": {i: v for i, v in enumerate(output_channel_names)},
        "target_field": {i: v for i, v in enumerate(params.field_tar_vars)},
    }

    results = {
        # Tensors & Normalized Arrays
        "prediction_tensor": pred_tensor,
        "prediction_array_norm": pred_norm,
        "input_tensor": inp_tensor,
        "input_array_norm": inp_np,
        "target_field_array_norm": aux["target_field_norm"],
        "target_obs_array_norm": aux["target_obs_res_norm"],
        "target_field_obs_array_norm": aux["target_field_obs_res_norm"],

        # Unnormalized Arrays (Physical Units)
        "prediction_residual_unnorm": pred_residual_unnorm,
        "target_residual_unnorm": target_residual_unnorm,
        "inp_pred_unnorm": inp_pred_unnorm,
        "prediction_analysis_unnorm": pred_analysis_unnorm,
        "target_analysis_unnorm": target_analysis_unnorm,

        # Metadata & Coordinates
        "channel_maps": channel_maps,
        "output_channel_names": output_channel_names,
        "obs_tar_mask_array": aux["obs_tar_mask"],
        "heldout_mask": aux["obs_mask"],
        "lat": aux["lat"],
        "lon": aux["lon"],
        "fake_station_report": aux["fake_station_report"],
    }

    return results


# ============================================================================
# PLOTTING
# ============================================================================

def plot_output_channel(results_dict, channel_name, 
                        channel_to_select="prediction_analysis_unnorm", 
                        colorbar_scale_style="normal",
                        abs_min=None, abs_max=None,
                        use_abs_err=False,
                        title_str=None, 
                        colorbar_label=None, 
                        plot_savepath=None, 
                        cmap='bwr'):
    """Plots one unnormalized output channel by variable name (e.g., 'output_t')."""
    output_names = results_dict['output_channel_names']
    if channel_name not in output_names:
        raise KeyError(
            f"Unknown channel '{channel_name}'. Available: {output_names}"
        )

    idx = output_names.index(channel_name)
    arr = results_dict[channel_to_select][idx]

    if use_abs_err:
        arr = np.abs(arr)
    
    lat = np.asarray(results_dict['lat'])
    lon = np.asarray(results_dict['lon'])
    extent = [float(np.min(lon)), float(np.max(lon)), float(np.min(lat)), float(np.max(lat))]

    if colorbar_scale_style == "centered":
        abs_val = np.nanmax(np.abs(arr))
        vmin, vmax = -abs_val, abs_val
    elif colorbar_scale_style == 'extreme':
        vmin, vmax = abs_min, abs_max
    elif colorbar_scale_style == "normal":
        vmin, vmax = None, None
    else:
        raise ValueError("colorbar_scale_style must be 'normal', 'extreme', or 'centered'")

    fig, ax = plt.subplots(figsize=(12, 6)) 
    im = ax.imshow(arr, origin='lower', cmap=cmap, extent=extent, aspect='auto', vmin=vmin, vmax=vmax)

    if title_str is None:
        ax.set_title(f"{channel_name} ({channel_to_select}) | min={np.nanmin(arr):.3f}, max={np.nanmax(arr):.3f}")
    else:
        ax.set_title(title_str)

    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')

    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.016)
    if colorbar_label is None:
        cbar.set_label(f"{channel_name} value")
    else:
        cbar.set_label(colorbar_label)

    if plot_savepath is not None:
        plt.savefig(plot_savepath, dpi=300, bbox_inches='tight')

    plt.tight_layout()
    plt.show()