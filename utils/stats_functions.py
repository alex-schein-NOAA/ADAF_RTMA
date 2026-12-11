"""Statistical evaluation of ADAF inference output (one NetCDF file per hour, named YYYY-MM-DD_HH.nc)."""

import argparse
import glob
import os
import textwrap
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
import multiprocessing as mp

import h5py
import hdf5plugin  # noqa: F401  registers Blosc2 filter used by the inference output
import numpy as np
import xarray as xr

DEFAULT_DATA_ROOT = "/scratch5/BMC/ai-datadepot/projects/aschein/ADAF_new/inference_output"
TOPO_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
						 "data_preparation_ges", "RTMA_TOPO_2p5km.nc")
VARIABLES = ("t", "q", "u10", "v10")
UNITS = {"t": "K", "q": "kg kg-1", "u10": "m s-1", "v10": "m s-1"}
# plots only; NetCDF stats keep UNITS. The data hold t in degrees C (data prep converts K to C), so plots say degC
PLOT_UNITS = {"q": (1000.0, "g kg-1"), "t": (1.0, "\u00b0C")}
TIME_FORMAT = "%Y-%m-%d_%H"
HOLDOUT_SUFFIX = "_hold_out_obs"
# Display names of known models in plot labels, titles and legends only (never in file names or paths); any other name is shown as is.
MODEL_ALIASES = {
	"lowres_24482305_resume_25521854": "Old loss",
	"lowres_24482305_resume_25521854_hold_out_obs": "Old loss (held out obs)",
	"lowres_24482305_resume_25521854_with_mesonet": "Old loss (with Mesonet obs)",
	"lowres_EXP_24482307_resume_25291934": "New loss",
	"lowres_EXP_24482307_resume_25291934_hold_out_obs": "New loss (held out obs)",
	"lowres_EXP_24482307_resume_25291934_with_mesonet": "New loss (with Mesonet obs)",
	"lowres_EXP_nogoes_24482308_resume_25391668": "New loss (no GOES)",
	"lowres_EXP_nogoes_24482308_resume_25391668_hold_out_obs": "New loss (no GOES) (held out obs)",
	"lowres_EXP_nogoes_24482308_resume_25391668_with_mesonet": "New loss (no GOES) (with Mesonet obs)",
}


def model_label(name):
	"""Plot label of a model (or other series) name: its alias in MODEL_ALIASES, else the name unchanged."""
	return MODEL_ALIASES.get(str(name), str(name))
GRID_SPACING_KM = 2.5
MAX_RADIUS_KM = 100.0
EARTH_RADIUS_KM = 6371.0
# subfolders of the bulk-stats output directory that the plots are sorted into (the stats .nc files stay in the top level)
BAR_CHART_DIR = "bar_charts"
HELDOUT_RADIAL_DIR = "heldout_radial_plots"
RMSE_TIMESERIES_DIR = "rmse_timeseries_plots"  # rmse_timeseries_* and heldout_rmse_timeseries_*


def plot_subdir(output_dir, name):
	"""output_dir/name, created if needed."""
	path = os.path.join(output_dir, name)
	os.makedirs(path, exist_ok=True)
	return path


def parse_hour(value):
	try:
		return datetime.strptime(value, TIME_FORMAT)
	except ValueError as exc:
		raise argparse.ArgumentTypeError(f"Invalid hour {value!r}; expected YYYY-MM-DD_HH.") from exc


def list_model_files(model_dir, start_time=None, end_time=None):
	"""Return sorted (datetime, path) pairs for hourly files within the inclusive time limits."""
	entries = []
	for path in glob.glob(os.path.join(model_dir, "*.nc")):
		try:
			file_time = datetime.strptime(os.path.basename(path)[:-3], TIME_FORMAT)
		except ValueError:
			continue
		if start_time is not None and file_time < start_time:
			continue
		if end_time is not None and file_time > end_time:
			continue
		entries.append((file_time, path))
	entries.sort()
	return entries


def model_file_path(model_dir, file_time):
	return os.path.join(model_dir, f"{file_time.strftime(TIME_FORMAT)}.nc")


def restrict_to_common_times(model_dirs, start_time=None, end_time=None):
	"""Return (sorted times present in every model dir, {model_dir: set of its times})."""
	model_times = {
		model_dir: {entry[0] for entry in list_model_files(model_dir, start_time, end_time)}
		for model_dir in model_dirs
	}
	for model_dir, times in model_times.items():
		if not times:
			raise FileNotFoundError(f"No hourly files found in {model_dir} for the requested time range.")
	common = sorted(set.intersection(*model_times.values()))
	if not common:
		raise ValueError("The requested models share no common output times.")
	excluded = {d: len(t) - len(common) for d, t in model_times.items() if len(t) > len(common)}
	if excluded:
		print(f"NOTE: temporal domain restricted to the {len(common)} times present in all models "
			  f"({common[0].strftime(TIME_FORMAT)} to {common[-1].strftime(TIME_FORMAT)}).")
		for model_dir, n_excluded in excluded.items():
			print(f"  {os.path.basename(os.path.normpath(model_dir))}: {n_excluded} file(s) excluded")
	else:
		print(f"All models share the same {len(common)} times "
			  f"({common[0].strftime(TIME_FORMAT)} to {common[-1].strftime(TIME_FORMAT)}).")
	return common, model_times


def write_missing_times_log(common_times, model_times, output_dir):
	"""Write missing_times_[start]_[end].txt listing hours inside the working domain absent from the common set."""
	start, end = common_times[0], common_times[-1]
	present = set(common_times)
	n_hours = int((end - start) / timedelta(hours=1)) + 1
	missing = [t for t in (start + timedelta(hours=h) for h in range(n_hours)) if t not in present]
	os.makedirs(output_dir, exist_ok=True)
	path = os.path.join(
		output_dir, f"missing_times_{start.strftime(TIME_FORMAT)}_{end.strftime(TIME_FORMAT)}.txt"
	)
	names = {d: os.path.basename(os.path.normpath(d)) for d in model_times}
	with open(path, "w") as log:
		log.write(f"# Working temporal domain: {start.strftime(TIME_FORMAT)} to {end.strftime(TIME_FORMAT)}\n")
		log.write(f"# Hours in domain: {n_hours}; used: {len(common_times)}; missing: {len(missing)}\n")
		log.write(f"# Models: {', '.join(names.values())}\n")
		log.write("# time\tmodels_missing_file\n")
		for t in missing:
			absent = [names[d] for d, times in model_times.items() if t not in times]
			log.write(f"{t.strftime(TIME_FORMAT)}\t{'ALL' if len(absent) == len(names) else ','.join(absent)}\n")
	print(f"Missing times in working domain: {len(missing)}; log written to {path}")
	return path


def _accumulate_chunk(paths, variables, land_mask=None):
	"""Per-file domain RMSE plus pixelwise |error|, signed error and squared error sums for a chunk of files.

	With land_mask (bool grid, True = land) also the per-file mean squared error over the land and over the water pixels,
	(n_files, n_variables, 2 regions [land, water]); else that last item is None."""
	rmse = np.full((len(paths), len(variables)), np.nan, dtype=np.float64)
	abs_sum = err_sum = sq_sum = None
	region_mse = None
	if land_mask is not None:
		land_mask = np.asarray(land_mask, dtype=bool)
		region_mse = np.full((len(paths), len(variables), 2), np.nan, dtype=np.float64)
	for file_idx, path in enumerate(paths):
		with h5py.File(path, "r") as h5:
			for var_idx, var in enumerate(variables):
				name = f"output_error_{var}"
				if name not in h5:
					raise KeyError(f"{path} is missing {name}.")
				err = h5[name][...].astype(np.float32, copy=False)
				if abs_sum is None:
					abs_sum = np.zeros((len(variables), *err.shape), dtype=np.float32)
					err_sum = np.zeros_like(abs_sum)
					sq_sum = np.zeros(abs_sum.shape, dtype=np.float64)
				elif err.shape != abs_sum.shape[1:]:
					raise ValueError(f"{path}: {name} shape {err.shape} != {abs_sum.shape[1:]}.")
				if not np.isfinite(err).all():
					raise ValueError(
						f"{path}: {name} has {err.size - np.isfinite(err).sum()} non-finite values; "
						"model output is expected to be complete."
					)
				square = np.square(err, dtype=np.float64)
				rmse[file_idx, var_idx] = np.sqrt(square.mean())
				if region_mse is not None:
					if land_mask.shape != square.shape:
						raise ValueError(f"{path}: the land mask {land_mask.shape} does not match the grid {square.shape}.")
					region_mse[file_idx, var_idx] = (square[land_mask].mean(), square[~land_mask].mean())
				abs_sum[var_idx] += np.abs(err)
				err_sum[var_idx] += err
				sq_sum[var_idx] += square
	return rmse, abs_sum, err_sum, sq_sum, region_mse


def _read_latlon(path):
	with h5py.File(path, "r") as h5:
		if "lat" in h5 and "lon" in h5:
			return h5["lat"][...], h5["lon"][...]
	return None, None


def grid_latlon(model_dir, times):
	"""(lat, lon) of the grid, read from the first inference file of a model."""
	lat, lon = _read_latlon(model_file_path(model_dir, times[0]))
	if lat is None:
		raise KeyError(f"{model_file_path(model_dir, times[0])} has no lat/lon.")
	return lat, lon


def compute_model_stats(model_dir, times, variables=VARIABLES, num_workers=1, files_per_task=None, land_mask=None):
	"""Compute domain-average RMSE time series and pixelwise MAE, bias and mean squared error for one model over the given times.

	With land_mask (bool grid, True = land) also the per-hour mean squared error over land and over water pixels
	(mse_region_<var>(time, region)), the input of the RMSE bootstrap by region."""
	paths = [model_file_path(model_dir, t) for t in times]
	if files_per_task is None:
		# each task returns full-domain accumulators, so keep the task count small
		files_per_task = max(1, -(-len(paths) // (4 * max(num_workers, 1))))
	chunks = [paths[i:i + files_per_task] for i in range(0, len(paths), files_per_task)]

	rmse_parts, region_parts, abs_sum, err_sum, sq_sum = [], [], None, None, None
	def reduce(result):
		nonlocal abs_sum, err_sum, sq_sum
		rmse_chunk, abs_chunk, err_chunk, sq_chunk, region_chunk = result
		rmse_parts.append(rmse_chunk)
		region_parts.append(region_chunk)
		if abs_sum is None:
			abs_sum, err_sum, sq_sum = abs_chunk, err_chunk, sq_chunk
		else:
			abs_sum += abs_chunk
			err_sum += err_chunk
			sq_sum += sq_chunk

	if num_workers > 1:
		with ProcessPoolExecutor(num_workers, mp_context=mp.get_context("spawn")) as pool:
			# map preserves chunk order, keeping RMSE rows aligned with times
			for done, result in enumerate(pool.map(_accumulate_chunk, chunks, [variables] * len(chunks), [land_mask] * len(chunks)), 1):
				reduce(result)
				print(f"  {os.path.basename(model_dir)}: {min(done * files_per_task, len(paths))}/{len(paths)} files", flush=True)
	else:
		for done, chunk in enumerate(chunks, 1):
			reduce(_accumulate_chunk(chunk, variables, land_mask))
			print(f"  {os.path.basename(model_dir)}: {min(done * files_per_task, len(paths))}/{len(paths)} files", flush=True)

	rmse = np.concatenate(rmse_parts, axis=0)
	mae = abs_sum / np.float32(len(paths))
	bias = err_sum / np.float32(len(paths))
	mse = sq_sum / len(paths)

	data_vars = {
		"n_samples": xr.DataArray(
			np.int32(len(paths)), attrs={"long_name": "Number of hourly samples used at every pixel"}
		),
	}
	for var_idx, var in enumerate(variables):
		units = UNITS.get(var, "")
		data_vars[f"rmse_{var}"] = xr.DataArray(
			rmse[:, var_idx].astype(np.float32), dims=("time",),
			attrs={"long_name": f"Domain-average RMSE of output_error_{var}", "units": units},
		)
		data_vars[f"mae_{var}"] = xr.DataArray(
			mae[var_idx], dims=("y", "x"),
			attrs={"long_name": f"Pixelwise mean absolute error of output_error_{var}", "units": units},
		)
		data_vars[f"bias_{var}"] = xr.DataArray(
			bias[var_idx], dims=("y", "x"),
			attrs={"long_name": f"Pixelwise mean (bias) of output_error_{var}", "units": units},
		)
		data_vars[f"mse_{var}"] = xr.DataArray(
			mse[var_idx].astype(np.float32), dims=("y", "x"),
			attrs={"long_name": f"Pixelwise mean squared error of output_error_{var}", "units": f"({units})^2"},
		)
		if land_mask is not None:
			data_vars[f"mse_region_{var}"] = xr.DataArray(
				np.concatenate(region_parts, axis=0)[:, var_idx], dims=("time", "region"),
				attrs={"long_name": f"Per-hour mean squared error of output_error_{var} over the land / water (ocean + lake) pixels",
					   "units": f"({units})^2"},
			)
	coords = {"time": np.array(times, dtype="datetime64[ns]")}
	if land_mask is not None:
		coords["region"] = ["land", "water"]
	lat, lon = _read_latlon(paths[0])
	if lat is not None and lat.shape == mae.shape[1:]:
		coords["lat"] = (("y", "x"), lat.astype(np.float32))
		coords["lon"] = (("y", "x"), lon.astype(np.float32))
	return xr.Dataset(data_vars, coords=coords, attrs={
		"model_dir": os.path.abspath(model_dir),
		"error_definition": "analysis - target field (output_error_* from inference files)",
		"start_time": times[0].strftime(TIME_FORMAT),
		"end_time": times[-1].strftime(TIME_FORMAT),
		"n_files": len(paths),
	})


def stats_filename(model_name, start_time, end_time):
	return f"{model_name}_{start_time.strftime(TIME_FORMAT)}_{end_time.strftime(TIME_FORMAT)}.nc"


def get_or_compute_model_stats(model_dir, times, output_dir, overwrite=False, need_mse=False, **kwargs):
	"""Load cached stats for a model if they match the requested times, otherwise compute and save them.

	need_mse: also require the pixelwise mse_<var> maps (needed for land/water RMSE); stats files written before they were added
	are recomputed in that case. If kwargs contains land_mask the file must also hold the per-hour land/water mean squared errors
	(mse_region_<var>, input of the RMSE bootstrap by region); files without them are recomputed too."""
	model_name = os.path.basename(os.path.normpath(model_dir))
	out_path = os.path.join(output_dir, stats_filename(model_name, times[0], times[-1]))
	if os.path.exists(out_path) and not overwrite:
		cached = xr.load_dataset(out_path)
		same_times = np.array_equal(cached.time.values, np.array(times, dtype="datetime64[ns]"))
		stats = ("rmse", "mae", "bias", "mse") if need_mse else ("rmse", "mae", "bias")
		required = [f"{stat}_{var}" for var in kwargs.get("variables", VARIABLES) for stat in stats]
		if kwargs.get("land_mask") is not None:
			required += [f"mse_region_{var}" for var in kwargs.get("variables", VARIABLES)]
		if same_times and "n_samples" in cached and all(name in cached for name in required):
			print(f"Loading cached stats: {out_path}")
			return model_name, cached
		if same_times and (need_mse or kwargs.get("land_mask") is not None):
			print(f"Cached stats of {model_name} lack the pixelwise mse maps or per-hour land/water mse; recomputing.")
	print(f"Computing stats for {model_name} ({len(times)} files)")
	ds = compute_model_stats(model_dir, times, **kwargs)
	save_stats(ds, out_path)
	print(f"Saved {out_path}")
	return model_name, ds


def save_stats(ds, out_path):
	os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
	encoding = {name: {"zlib": True, "complevel": 4} for name in ds.data_vars if ds[name].ndim > 0}
	ds.to_netcdf(out_path, engine="netcdf4", mode="w", encoding=encoding)


def _rmse(a, b):
	return np.sqrt(np.mean(np.square(a.astype(np.float64) - b)))


def _radial_offsets(max_radius_km):
	"""Pixel offsets within max_radius_km and their ring index (distance rounded to whole grid cells)."""
	r_max = int(max_radius_km // GRID_SPACING_KM)
	dy, dx = np.mgrid[-r_max:r_max + 1, -r_max:r_max + 1]
	dist = np.hypot(dy, dx)
	keep = dist <= r_max
	return dy[keep], dx[keep], np.rint(dist[keep]).astype(np.intp), r_max + 1


def _radial_sums(values, bins, n_bins):
	"""[sum, sum of squares] per ring."""
	values = values.astype(np.float64)
	return np.stack((np.bincount(bins, values, n_bins), np.bincount(bins, values * values, n_bins)))


def _heldout_chunk(times, model_dirs, holdout_dirs, variables, max_radius_km=MAX_RADIUS_KM):
	"""Held-out station RMSE at the analysis hour, plus errors binned by distance from each station."""
	n_t, n_m, n_v = len(times), len(model_dirs), len(variables)
	rmse_obs = np.full((n_t, n_m, n_v), np.nan)
	rmse_anl = np.full((n_t, n_m, n_v), np.nan)
	rmse_ref = np.full((n_t, n_v), np.nan)
	n_stations = np.zeros(n_t, dtype=np.int32)
	n_excluded = np.zeros(n_t, dtype=np.int32)
	off_y, off_x, off_bin, n_bins = _radial_offsets(max_radius_km)
	rad_count = np.zeros(n_bins)
	rad_obs = np.zeros((n_m, n_v, 2, n_bins))
	rad_anl = np.zeros((n_m, n_v, 2, n_bins))
	rad_ref = np.zeros((n_v, 2, n_bins))
	for t_idx, file_time in enumerate(times):
		common = union = None
		for holdout_dir in holdout_dirs:
			path = model_file_path(holdout_dir, file_time)
			with h5py.File(path, "r") as h5:
				if "held_out_obs" not in h5:
					raise KeyError(f"{path} is missing held_out_obs.")
				# last obs_time_window entry is the analysis hour
				held = h5["held_out_obs"][-1].astype(bool)
			common = held if common is None else common & held
			union = held if union is None else union | held
		idx = np.flatnonzero(common)
		n_stations[t_idx] = idx.size
		n_excluded[t_idx] = np.count_nonzero(union) - idx.size
		if idx.size == 0:
			continue

		height, width = common.shape
		st_y, st_x = np.unravel_index(idx, common.shape)
		pix_y = st_y[:, None] + off_y[None, :]
		pix_x = st_x[:, None] + off_x[None, :]
		inside = (pix_y >= 0) & (pix_y < height) & (pix_x >= 0) & (pix_x < width)
		pix = (pix_y * width + pix_x)[inside]
		bins = np.broadcast_to(off_bin, inside.shape)[inside]
		station = np.broadcast_to(np.arange(idx.size)[:, None], inside.shape)[inside]
		rad_count += np.bincount(bins, minlength=n_bins)

		for m_idx, model_dir in enumerate(model_dirs):
			path = model_file_path(model_dir, file_time)
			with h5py.File(path, "r") as h5:
				for v_idx, var in enumerate(variables):
					for name in (f"output_{var}", f"output_error_{var}", f"obs_{var}", f"rtma_anl_{var}"):
						if name not in h5:
							raise KeyError(f"{path} is missing {name}.")
					obs = h5[f"obs_{var}"][-1].ravel()[idx].astype(np.float64)
					if not np.isfinite(obs).all():
						raise ValueError(
							f"{path}: obs_{var} is missing at {np.count_nonzero(~np.isfinite(obs))} "
							"held-out station(s); were the models run on different input files?"
						)
					output = h5[f"output_{var}"][...].ravel()
					error = h5[f"output_error_{var}"][...].ravel()
					rmse_obs[t_idx, m_idx, v_idx] = _rmse(output[idx], obs)
					rmse_anl[t_idx, m_idx, v_idx] = np.sqrt(np.mean(np.square(error[idx].astype(np.float64))))
					diff_obs = output[pix] - obs[station]
					diff_anl = error[pix]
					if not (np.isfinite(diff_obs).all() and np.isfinite(diff_anl).all()):
						raise ValueError(f"{path}: non-finite output_{var} within {max_radius_km} km of a held-out station.")
					rad_obs[m_idx, v_idx] += _radial_sums(diff_obs, bins, n_bins)
					rad_anl[m_idx, v_idx] += _radial_sums(diff_anl, bins, n_bins)
					if m_idx == 0:
						rtma = h5[f"rtma_anl_{var}"][...].ravel()
						rmse_ref[t_idx, v_idx] = _rmse(rtma[idx], obs)
						diff_ref = rtma[pix] - obs[station]
						if not np.isfinite(diff_ref).all():
							raise ValueError(f"{path}: non-finite rtma_anl_{var} within {max_radius_km} km of a held-out station.")
						rad_ref[v_idx] += _radial_sums(diff_ref, bins, n_bins)
	return rmse_obs, rmse_anl, rmse_ref, n_stations, n_excluded, rad_count, rad_obs, rad_anl, rad_ref


def compute_heldout_stats(model_dirs, times, variables=VARIABLES, num_workers=1, max_radius_km=MAX_RADIUS_KM):
	"""RMSE at held-out stations for all models, vs station obs and vs RTMA analysis, as time series
	and as a function of distance from the station (up to max_radius_km).

	Stations are those held out in every *_hold_out_obs model at that hour, so all models are
	scored on the same locations and none of the holdout models saw them.
	"""
	holdout_dirs = [d for d in model_dirs if os.path.normpath(d).endswith(HOLDOUT_SUFFIX)]
	if not holdout_dirs:
		raise ValueError(f"No model directory ends with {HOLDOUT_SUFFIX}.")
	times_per_task = max(1, -(-len(times) // (4 * max(num_workers, 1))))
	chunks = [times[i:i + times_per_task] for i in range(0, len(times), times_per_task)]
	args = [(chunk, model_dirs, holdout_dirs, variables, max_radius_km) for chunk in chunks]
	parts = []
	if num_workers > 1:
		with ProcessPoolExecutor(num_workers, mp_context=mp.get_context("spawn")) as pool:
			for done, result in enumerate(pool.map(_heldout_chunk, *zip(*args)), 1):
				parts.append(result)
				print(f"  held-out stations: {min(done * times_per_task, len(times))}/{len(times)} times", flush=True)
	else:
		for done, arg in enumerate(args, 1):
			parts.append(_heldout_chunk(*arg))
			print(f"  held-out stations: {min(done * times_per_task, len(times))}/{len(times)} times", flush=True)
	rmse_obs, rmse_anl, rmse_ref, n_stations, n_excluded = (
		np.concatenate([part[i] for part in parts], axis=0) for i in range(5)
	)
	rad_count, rad_obs, rad_anl, rad_ref = (sum(part[i] for part in parts) for i in range(5, 9))
	radius = np.arange(rad_count.size) * GRID_SPACING_KM
	denom = np.where(rad_count > 0, rad_count, np.nan)

	if n_excluded.any():
		print(f"NOTE: held-out stations differ between holdout models at {np.count_nonzero(n_excluded)} "
			  f"time(s); {int(n_excluded.sum())} station-hours not held out in every model were excluded.")
	if (n_stations == 0).any():
		print(f"WARNING: {np.count_nonzero(n_stations == 0)} time(s) have no common held-out stations (RMSE is NaN).")

	model_names = [os.path.basename(os.path.normpath(d)) for d in model_dirs]
	data_vars = {
		"n_heldout": xr.DataArray(n_stations, dims=("time",), attrs={
			"long_name": "Number of stations held out in every holdout model at the analysis hour"}),
		"n_heldout_excluded": xr.DataArray(n_excluded, dims=("time",), attrs={
			"long_name": "Held-out stations dropped because they were not held out in every holdout model"}),
		"radial_n": xr.DataArray(rad_count.astype(np.int64), dims=("radius",), attrs={
			"long_name": "Number of (station, pixel, hour) samples in each distance ring"}),
	}
	radial_kinds = {
		"obs": (rad_obs, "output_{var} - held-out station obs_{var}"),
		"anl": (rad_anl, "output_{var} - rtma_anl_{var}"),
		"rtma_anl_obs": (rad_ref, "rtma_anl_{var} - held-out station obs_{var}"),
	}
	for v_idx, var in enumerate(variables):
		units = UNITS.get(var, "")
		data_vars[f"rmse_obs_{var}"] = xr.DataArray(
			rmse_obs[:, :, v_idx].T.astype(np.float32), dims=("model", "time"),
			attrs={"long_name": f"RMSE of output_{var} vs obs_{var} at held-out stations", "units": units},
		)
		data_vars[f"rmse_anl_{var}"] = xr.DataArray(
			rmse_anl[:, :, v_idx].T.astype(np.float32), dims=("model", "time"),
			attrs={"long_name": f"RMSE of output_{var} vs rtma_anl_{var} at held-out stations", "units": units},
		)
		data_vars[f"rmse_rtma_anl_obs_{var}"] = xr.DataArray(
			rmse_ref[:, v_idx].astype(np.float32), dims=("time",),
			attrs={"long_name": f"RMSE of rtma_anl_{var} vs obs_{var} at held-out stations", "units": units},
		)
		for kind, (sums, description) in radial_kinds.items():
			sums = sums[v_idx] if sums.ndim == 3 else sums[:, v_idx]
			dims = ("radius",) if sums.ndim == 2 else ("model", "radius")
			mean = sums[..., 0, :] / denom
			rmse = np.sqrt(np.maximum(sums[..., 1, :] / denom, 0))
			label = description.format(var=var)
			data_vars[f"radial_rmse_{kind}_{var}"] = xr.DataArray(
				rmse.astype(np.float32), dims=dims,
				attrs={"long_name": f"RMSE of {label} vs distance from held-out station", "units": units},
			)
			data_vars[f"radial_bias_{kind}_{var}"] = xr.DataArray(
				mean.astype(np.float32), dims=dims,
				attrs={"long_name": f"Mean of {label} vs distance from held-out station", "units": units},
			)
	return xr.Dataset(
		data_vars,
		coords={
			"model": np.array(model_names, dtype=object),
			"time": np.array(times, dtype="datetime64[ns]"),
			"radius": ("radius", radius, {
				"units": "km",
				"long_name": f"Distance from held-out station, rounded to the nearest {GRID_SPACING_KM} km grid cell",
			}),
		},
		attrs={
			"holdout_models": ", ".join(os.path.basename(os.path.normpath(d)) for d in holdout_dirs),
			"station_definition": "held_out_obs at the analysis hour (last obs_time_window entry), "
								  "intersected across holdout models",
			"start_time": times[0].strftime(TIME_FORMAT),
			"end_time": times[-1].strftime(TIME_FORMAT),
		},
	)


def get_or_compute_heldout_stats(model_dirs, times, output_dir, overwrite=False, **kwargs):
	"""Load heldout_stats_[start]_[end].nc if it matches the requested models and times, otherwise recompute."""
	out_path = os.path.join(output_dir, stats_filename("heldout_stats", times[0], times[-1]))
	model_names = [os.path.basename(os.path.normpath(d)) for d in model_dirs]
	if os.path.exists(out_path) and not overwrite:
		cached = xr.load_dataset(out_path)
		same_times = np.array_equal(cached.time.values, np.array(times, dtype="datetime64[ns]"))
		same_models = list(cached.model.values) == model_names
		required = [f"{prefix}_{kind}_{var}" for var in kwargs.get("variables", VARIABLES)
					for kind in ("obs", "anl") for prefix in ("rmse", "radial_rmse")]
		same_radius = "radius" in cached.coords and float(cached.radius.max()) == float(
			int(kwargs.get("max_radius_km", MAX_RADIUS_KM) // GRID_SPACING_KM) * GRID_SPACING_KM)
		if same_times and same_models and same_radius and all(name in cached for name in required):
			print(f"Loading cached held-out station stats: {out_path}")
			return cached
	print(f"Computing held-out station stats for {len(model_dirs)} models ({len(times)} times)")
	ds = compute_heldout_stats(model_dirs, times, **kwargs)
	save_stats(ds, out_path)
	print(f"Saved {out_path}")
	return ds


def haversine_km(lat1, lon1, lat2, lon2):
	lat1, lon1, lat2, lon2 = (np.radians(np.asarray(a, dtype=np.float64)) for a in (lat1, lon1, lat2, lon2))
	a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
	return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def load_stations(path, variables=VARIABLES):
	"""All stations reporting at the analysis hour (finite obs_<var> for any variable).

	Returns a dict of 1-D arrays y, x, lat, lon (degrees east, -180..180) and held_out (None if the
	file has no held_out_obs).
	"""
	with h5py.File(path, "r") as h5:
		for name in ("lat", "lon", *(f"obs_{var}" for var in variables)):
			if name not in h5:
				raise KeyError(f"{path} is missing {name}.")
		present = np.zeros(h5["lat"].shape, dtype=bool)
		for var in variables:
			present |= np.isfinite(h5[f"obs_{var}"][-1])
		y, x = np.nonzero(present)
		lat = h5["lat"][...][y, x].astype(np.float64)
		lon = (h5["lon"][...][y, x].astype(np.float64) + 180) % 360 - 180
		held = h5["held_out_obs"][-1][y, x].astype(bool) if "held_out_obs" in h5 else None
	return {"y": y, "x": x, "lat": lat, "lon": lon, "held_out": held}


def find_stations_near(stations, lat, lon, radius_km):
	"""Stations from load_stations within radius_km of (lat, lon) as a list of dicts, nearest first."""
	dist = haversine_km(lat, lon, stations["lat"], stations["lon"])
	keep = np.flatnonzero(dist <= radius_km)
	keep = keep[np.argsort(dist[keep], kind="stable")]
	nearby = []
	for k in keep:
		station = {
			"y": int(stations["y"][k]), "x": int(stations["x"][k]),
			"lat": float(stations["lat"][k]), "lon": float(stations["lon"][k]),
			"distance_km": float(dist[k]),
		}
		if stations["held_out"] is not None:
			station["held_out"] = bool(stations["held_out"][k])
		nearby.append(station)
	return nearby


FAKE_STATION_UNIT_SCALE = {"t": 1.0, "q": 1e-3, "u10": 1.0, "v10": 1.0}  # offset in plot units -> file units (q: g/kg -> kg/kg)
FAKE_STATION_MAX_SNAP_KM = 5.0  # a lat/lon further than this from every grid point is outside the domain


def fake_station_dirname(spec):
	"""Folder name of a fake station: fake_station_x_<x>_y_<y>."""
	return f"fake_station_x_{spec['x']}_y_{spec['y']}"


FAKE_STATION_TAG_ORDER = (("t", "t"), ("q", "q"), ("u10", "u"), ("v10", "v"))  # (variable, short name), fixed folder order


def fake_station_tag(spec):
	"""Folder name of a station's perturbation in t/q/u/v order, e.g. 't+1_q+0.05_u-1_v-0.5' ('background' if none).
	Offsets are in plot units (t degC, q g/kg, winds m/s)."""
	offsets = spec["offsets_display"]
	parts = [f"{short}{offsets[var]:+g}" for var, short in FAKE_STATION_TAG_ORDER if var in offsets]
	return "_".join(parts) if parts else "background"


def fake_station_background(input_file, y, x, var, stats_path):
	"""RTMA first-guess value of var at grid point (y, x) of a model input file, in the file's physical units (t degC, q kg/kg,
	winds m/s): the background a fake station there is built from (de-normalized with the stats file)."""
	import pandas as pd

	stats = pd.read_csv(stats_path).set_index("variable")
	vmin, vmax = float(stats.loc[f"rtma_ges_{var}", "min"]), float(stats.loc[f"rtma_ges_{var}", "max"])
	with h5py.File(input_file, "r") as h5:
		norm = float(h5[f"rtma_ges_{var}"][y, x])
	return (norm + 1.0) * (vmax - vmin) / 2.0 + vmin


def parse_fake_stations(index_specs, latlon_specs, lat2d, lon2d, variables=VARIABLES):
	"""Fake station specs from command-line token lists.

	index_specs: [["Y", "X", "t=+1", ...], ...]; latlon_specs: [["LAT", "LON", "t=+1", ...], ...] (lon -180..180 or 0..360;
	snapped to the nearest grid point, which must be within FAKE_STATION_MAX_SNAP_KM). The "var=delta" tokens give the
	perturbation of the RTMA background at that station in plot units (t in degC, q in g/kg, u10/v10 in m/s); variables
	without a token report the background itself. Returns a list of dicts: y, x, lat, lon (grid point), snap_km,
	offsets (file units, as insert_fake_stations wants) and offsets_display (plot units).
	"""
	lat2d, lon2d = np.asarray(lat2d, dtype=np.float64), (np.asarray(lon2d, dtype=np.float64) + 180) % 360 - 180

	def split(tokens, n_coords, label):
		if len(tokens) < n_coords:
			raise ValueError(f"{label} needs {n_coords} coordinates, got {tokens}.")
		offsets = {}
		for token in tokens[n_coords:]:
			var, sep, value = token.partition("=")
			if not sep or var not in variables:
				raise ValueError(f"{label}: expected var=delta with var in {list(variables)}, got {token!r}.")
			if var in offsets:
				raise ValueError(f"{label}: {var} is given twice.")
			offsets[var] = float(value)
		return tokens[:n_coords], offsets

	specs = []
	for tokens in index_specs or []:
		(y, x), offsets = split(tokens, 2, "--fake_station")
		y, x = int(y), int(x)
		if not (0 <= y < lat2d.shape[0] and 0 <= x < lat2d.shape[1]):
			raise ValueError(f"--fake_station ({y}, {x}) is outside the {lat2d.shape[0]}x{lat2d.shape[1]} grid.")
		specs.append({"y": y, "x": x, "snap_km": 0.0, "offsets_display": offsets})
	for tokens in latlon_specs or []:
		(lat, lon), offsets = split(tokens, 2, "--fake_station_latlon")
		lat, lon = float(lat), (float(lon) + 180) % 360 - 180
		if not -90 <= lat <= 90:
			raise ValueError(f"--fake_station_latlon latitude {lat} is outside -90..90.")
		dist = haversine_km(lat, lon, lat2d, lon2d)
		y, x = np.unravel_index(np.nanargmin(dist), dist.shape)
		if dist[y, x] > FAKE_STATION_MAX_SNAP_KM:
			raise ValueError(f"({lat}, {lon}) is {dist[y, x]:.1f} km from the nearest grid point: outside the domain.")
		specs.append({"y": int(y), "x": int(x), "snap_km": float(dist[y, x]), "offsets_display": offsets})
	if not specs:
		raise ValueError("Give at least one --fake_station or --fake_station_latlon.")
	keys = [(s["y"], s["x"]) for s in specs]
	if len(set(keys)) != len(keys):
		raise ValueError(f"Fake stations resolve to duplicate grid points: {keys}.")
	for spec in specs:
		spec["lat"], spec["lon"] = float(lat2d[spec["y"], spec["x"]]), float(lon2d[spec["y"], spec["x"]])
		spec["offsets"] = {var: delta * FAKE_STATION_UNIT_SCALE[var] for var, delta in spec["offsets_display"].items()}
	return specs


def build_land_water_mask(lat2d, lon2d, scale="10m", chunk_rows=64):
	"""Boolean land mask (True = land, False = ocean or lake) of the grid points, from the Natural Earth polygons in the
	cartopy cache: land = inside the physical "land" polygons and not inside the "lakes" polygons. The RTMA grid has no
	land-sea field (the GRIB files carry orography but no mask), and orography == 0 would label lakes as land.
	lon2d may be 0..360 or -180..180; points are tested at their grid-point centre."""
	import shapely
	from cartopy.io import shapereader

	lat2d = np.asarray(lat2d, dtype=np.float64)
	lon2d = (np.asarray(lon2d, dtype=np.float64) + 180) % 360 - 180
	box = shapely.box(float(lon2d.min()) - 1, float(lat2d.min()) - 1, float(lon2d.max()) + 1, float(lat2d.max()) + 1)

	def clipped(name):  # clipping to the domain keeps the point-in-polygon tests fast
		path = shapereader.natural_earth(resolution=scale, category="physical", name=name)
		geoms = [shapely.intersection(shapely.make_valid(g), box) for g in shapereader.Reader(path).geometries()]
		union = shapely.union_all([g for g in geoms if not g.is_empty])
		shapely.prepare(union)
		return union

	land, lakes = clipped("land"), clipped("lakes")
	mask = np.zeros(lat2d.shape, dtype=bool)
	for start in range(0, lat2d.shape[0], chunk_rows):
		rows = slice(start, start + chunk_rows)
		x, y = lon2d[rows].ravel(), lat2d[rows].ravel()
		inside = shapely.contains_xy(land, x, y) & ~shapely.contains_xy(lakes, x, y)
		mask[rows] = inside.reshape(lat2d[rows].shape)
	return mask


def _geodesic_circle(lat, lon, radius_km, n_points=361):
	"""Lat/lon of points radius_km from (lat, lon) on a sphere."""
	lat1, lon1 = np.radians(lat), np.radians(lon)
	bearing = np.linspace(0, 2 * np.pi, n_points)
	d = radius_km / EARTH_RADIUS_KM
	lat2 = np.arcsin(np.sin(lat1) * np.cos(d) + np.cos(lat1) * np.sin(d) * np.cos(bearing))
	lon2 = lon1 + np.arctan2(np.sin(bearing) * np.sin(d) * np.cos(lat1), np.cos(d) - np.sin(lat1) * np.sin(lat2))
	return np.degrees(lat2), np.degrees(lon2)


def load_topo_window(y, x, half_cells, topo_path=TOPO_PATH):
	"""lat, lon, orog [m] of the RTMA grid window of +-half_cells around grid point (y, x)."""
	with xr.open_dataset(topo_path) as ds:
		window = ds.isel(y=slice(max(y - half_cells, 0), y + half_cells + 1),
						 x=slice(max(x - half_cells, 0), x + half_cells + 1))
		return (window.latitude.values, (window.longitude.values + 180) % 360 - 180, window.orog.values)


def _add_map_borders(ax, scale):
	import cartopy.feature as cfeature
	ax.add_feature(cfeature.NaturalEarthFeature("physical", "lakes", scale), facecolor="#d4e6f1",
				   edgecolor="#8fb3c9", linewidth=0.4, zorder=0.5)
	ax.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", scale), facecolor="none",
				   edgecolor="#2b434c", linewidth=0.8, zorder=1)
	ax.add_feature(cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", scale),
				   facecolor="none", edgecolor="#2b434c", linewidth=0.8, zorder=1)
	ax.add_feature(cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lakes", scale),
				   facecolor="none", edgecolor="#a7b2ae", linewidth=0.5, zorder=1)
	ax.set_facecolor("#eaf1ed")


def _draw_overview(overview, stations, held, selected, detail_crs, half_m, colors):
	"""CONUS overview: all stations, detail-view box, starred selected station."""
	import cartopy.crs as ccrs
	pc = ccrs.PlateCarree()
	overview.set_extent((-121, -72, 22, 51), crs=pc)
	_add_map_borders(overview, "50m")
	overview.scatter(stations["lon"][~held], stations["lat"][~held], s=1.5, c=colors["visible"],
					 transform=pc, zorder=2, alpha=0.6)
	overview.scatter(stations["lon"][held], stations["lat"][held], s=3, c=colors["held_out"],
					 transform=pc, zorder=2, alpha=0.8)
	box = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * half_m
	overview.plot(box[:, 0], box[:, 1], color="#263238", lw=1.4, transform=detail_crs, zorder=4)
	overview.scatter(selected["lon"], selected["lat"], s=160, marker="*", facecolor=colors["star"],
					 edgecolor="#263238", linewidth=0.8, transform=pc, zorder=5)
	overview.set_title("CONUS overview (box = detail view)", loc="left", fontsize=11)


def plot_station_map(stations, selected, search_lat, search_lon, radius_km, out_path, title, subtitle,
					 selected_label="Selected station", max_labels=60, topo_path=TOPO_PATH):
	"""Two-panel station map: large detail view (radius_km + 20% around the selected station) and a CONUS overview.

	The detail view is shaded with RTMA terrain height from topo_path, which must be on the inference grid.
	Held-out stations are drawn separately when stations["held_out"] is available; stations in the detail
	view are labelled with (y, x) when there are at most max_labels of them.
	"""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	from matplotlib.colors import LinearSegmentedColormap
	from matplotlib.lines import Line2D
	import cartopy.crs as ccrs

	colors = {"visible": "#177b74", "held_out": "#c83f40", "star": "#f7e27a", "search": "#3a4f9c"}
	held = stations["held_out"] if stations["held_out"] is not None else np.zeros(stations["y"].size, bool)
	half_m = 1.2 * radius_km * 1000.0
	detail_crs = ccrs.AzimuthalEquidistant(central_longitude=selected["lon"], central_latitude=selected["lat"])
	pc = ccrs.PlateCarree()

	fig = plt.figure(figsize=(13.5, 8), facecolor="#f6f8f6")
	# detail width matches its height so the square map fills the axes
	detail_box = (0.045, 0.11, 0.72 * 8 / 13.5, 0.72)
	detail = fig.add_axes(detail_box, projection=detail_crs)
	cbar_ax = fig.add_axes((detail_box[0] + detail_box[2] + 0.008, detail_box[1], 0.012, detail_box[3]))
	overview = fig.add_axes((0.55, 0.30, 0.44, 0.50), projection=ccrs.LambertConformal(
		central_longitude=-96, central_latitude=39, standard_parallels=(33, 45)))
	overview.set_anchor("W")

	# detail panel
	detail.set_extent((-half_m, half_m, -half_m, half_m), crs=detail_crs)
	_add_map_borders(detail, "10m")
	half_cells = int(np.ceil(half_m * 1.5e-3 / GRID_SPACING_KM)) + 2
	topo_lat, topo_lon, orog = load_topo_window(selected["y"], selected["x"], half_cells, topo_path)
	centre = (selected["y"] - max(selected["y"] - half_cells, 0), selected["x"] - max(selected["x"] - half_cells, 0))
	if abs(topo_lat[centre] - selected["lat"]) > 1e-3 or abs(topo_lon[centre] - selected["lon"]) > 1e-3:
		raise ValueError(f"{topo_path} is not on the inference grid.")
	# drop the blue (sea) end of the terrain colormap and pre-blend with white (alpha on a mesh shows cell seams)
	land = plt.get_cmap("terrain")(np.linspace(0.25, 1.0, 256))
	land[:, :3] = 0.75 * land[:, :3] + 0.25
	terrain = LinearSegmentedColormap.from_list("land", land)
	mesh = detail.pcolormesh(topo_lon, topo_lat, orog, cmap=terrain, shading="nearest",
							 linewidth=0, antialiased=False, transform=pc, zorder=0, rasterized=True)
	cbar = fig.colorbar(mesh, cax=cbar_ax)
	cbar.set_label("Terrain height [m]", fontsize=10)
	cbar.ax.tick_params(labelsize=9)
	in_view = haversine_km(selected["lat"], selected["lon"], stations["lat"], stations["lon"]) <= half_m * 1.5e-3
	is_selected = (stations["y"] == selected["y"]) & (stations["x"] == selected["x"])
	for label, mask, marker, size in (("visible", ~held, "o", 28), ("held_out", held, "X", 55)):
		pick = in_view & mask & ~is_selected
		detail.scatter(stations["lon"][pick], stations["lat"][pick], s=size, c=colors[label], marker=marker,
					   edgecolor="white", linewidths=0.4, transform=pc, zorder=3)
	if np.count_nonzero(in_view) <= max_labels:
		for k in np.flatnonzero(in_view & ~is_selected):
			detail.annotate(f"({stations['y'][k]}, {stations['x'][k]})",
							detail_crs.transform_point(stations["lon"][k], stations["lat"][k], pc),
							xytext=(4, 4), textcoords="offset points", fontsize=7, color="#23383a", zorder=4,
							annotation_clip=True)
	circle_lat, circle_lon = _geodesic_circle(search_lat, search_lon, radius_km)
	detail.plot(circle_lon, circle_lat, "--", color=colors["search"], lw=1.4, transform=pc, zorder=2)
	detail.scatter(search_lon, search_lat, s=90, marker="+", c=colors["search"], linewidths=1.6,
				   transform=pc, zorder=4)
	detail.scatter(selected["lon"], selected["lat"], s=320, marker="*", facecolor=colors["star"],
				   edgecolor="#263238", linewidth=1.0, transform=pc, zorder=5)
	grid = detail.gridlines(draw_labels=True, linewidth=0.3, color="#90a4ae", alpha=0.7,
							x_inline=False, y_inline=False)
	grid.top_labels = grid.right_labels = False
	grid.xlabel_style = grid.ylabel_style = {"size": 9}

	# overview panel
	_draw_overview(overview, stations, held, selected, detail_crs, half_m, colors)

	fig.suptitle(title, x=0.02, y=0.97, ha="left", fontsize=18, fontweight="bold", color="#23383a")
	fig.text(0.02, 0.905, subtitle, fontsize=10.5, color="#405459", va="top")
	visible_label = "Assimilated station" if stations["held_out"] is not None else "Station"
	legend = [Line2D([0], [0], marker="o", linestyle="none", markersize=7, color=colors["visible"],
					 label=f"{visible_label} ({np.count_nonzero(~held):,})")]
	if stations["held_out"] is not None:
		legend.append(Line2D([0], [0], marker="X", linestyle="none", markersize=8, color=colors["held_out"],
							 label=f"Held-out station ({np.count_nonzero(held):,})"))
	legend += [
		Line2D([0], [0], marker="*", linestyle="none", markersize=15, markerfacecolor=colors["star"],
			   markeredgecolor="#263238", label=f"{selected_label} ({selected['y']}, {selected['x']})"),
		Line2D([0], [0], marker="+", color=colors["search"], linestyle="--", markersize=10,
			   label=f"Search point and {radius_km:g} km radius"),
	]
	fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.56, 0.12), frameon=False, fontsize=10)
	os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
	fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
	plt.close(fig)
	return out_path


def field_map_limits(fields, lat, lon, selected, half_width_km):
	"""(min, max) of the given full-domain fields within the map view (box corners included).

	Pass the fields of several maps to get one colour range shared by all of them.
	"""
	half_cells = int(np.ceil(half_width_km * 1000.0 * 1.5e-3 / GRID_SPACING_KM)) + 2
	window = (slice(max(selected["y"] - half_cells, 0), selected["y"] + half_cells + 1),
			  slice(max(selected["x"] - half_cells, 0), selected["x"] + half_cells + 1))
	in_box = haversine_km(selected["lat"], selected["lon"], lat[window], lon[window]) <= half_width_km * np.sqrt(2)
	return (min(float(np.nanmin(field[window][in_box])) for field in fields),
			max(float(np.nanmax(field[window][in_box])) for field in fields))


def denial_map_vmax(fields, lat, lon, selected, half_width_km):
	"""Largest |value| of the given full-domain fields within the denial-map view (box corners included).

	Pass the fields of several maps to get one symmetric colour limit shared by all of them.
	"""
	low, high = field_map_limits(fields, lat, lon, selected, half_width_km)
	return max(abs(low), abs(high)) or 1e-12


def plot_denial_map(diff, lat, lon, stations, selected, half_width_km, out_path, title, subtitle,
					colorbar_label, topo_path=TOPO_PATH, station_label="Denied station", title2=None, vmax=None,
					vmin=None, cmap="RdBu_r"):
	"""Station-map layout showing a full-domain field, by default a difference (e.g. with minus without a station).

	Detail view: the field within half_width_km of the selected station, terrain contours from topo_path and
	reporting stations; CONUS overview with the detail box. By default the colour scale is symmetric about zero
	(diverging cmap); give vmin and vmax (and a cmap) for a field that is not centred on zero.
	lat/lon are the full-domain grid (lon in -180..180). station_label names the starred station in the legend.
	title2 is an optional second, smaller title line placed between the title and the subtitle.
	vmax sets the upper colour limit; by default it is the largest |value| in view (see denial_map_vmax), and
	vmin defaults to -vmax.
	"""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	from matplotlib.lines import Line2D
	from matplotlib.ticker import MaxNLocator
	import cartopy.crs as ccrs

	colors = {"visible": "#263238", "held_out": "#c83f40", "star": "#f7e27a"}
	half_m = half_width_km * 1000.0
	detail_crs = ccrs.AzimuthalEquidistant(central_longitude=selected["lon"], central_latitude=selected["lat"])
	pc = ccrs.PlateCarree()

	fig = plt.figure(figsize=(13.5, 8), facecolor="#f6f8f6")
	detail_box = (0.045, 0.11, 0.72 * 8 / 13.5, 0.72)
	detail = fig.add_axes(detail_box, projection=detail_crs)
	cbar_ax = fig.add_axes((detail_box[0] + detail_box[2] + 0.008, detail_box[1], 0.012, detail_box[3]))
	overview = fig.add_axes((0.55, 0.30, 0.44, 0.50), projection=ccrs.LambertConformal(
		central_longitude=-96, central_latitude=39, standard_parallels=(33, 45)))
	overview.set_anchor("W")

	detail.set_extent((-half_m, half_m, -half_m, half_m), crs=detail_crs)
	_add_map_borders(detail, "10m")
	# 1.5x covers the box corners (sqrt 2) plus grid rotation
	half_cells = int(np.ceil(half_m * 1.5e-3 / GRID_SPACING_KM)) + 2
	window = (slice(max(selected["y"] - half_cells, 0), selected["y"] + half_cells + 1),
			  slice(max(selected["x"] - half_cells, 0), selected["x"] + half_cells + 1))
	win_diff, win_lat, win_lon = diff[window], lat[window], lon[window]
	if vmax is None:
		vmax = denial_map_vmax([diff], lat, lon, selected, half_width_km)
	if vmin is None:
		vmin = -vmax
	mesh = detail.pcolormesh(win_lon, win_lat, win_diff, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest",
							 linewidth=0, antialiased=False, transform=pc, zorder=0.6, rasterized=True)
	cbar = fig.colorbar(mesh, cax=cbar_ax)
	cbar.set_label(colorbar_label, fontsize=10)
	cbar.ax.tick_params(labelsize=9)

	topo_lat, topo_lon, orog = load_topo_window(selected["y"], selected["x"], half_cells, topo_path)
	levels = MaxNLocator(8).tick_values(float(np.nanmin(orog)), float(np.nanmax(orog)))
	detail.contour(topo_lon, topo_lat, orog, levels=levels, colors="#5d4037", linewidths=0.5, alpha=0.6,
				   transform=pc, zorder=1.5)

	in_view = haversine_km(selected["lat"], selected["lon"], stations["lat"], stations["lon"]) <= half_m * 1.5e-3
	is_selected = (stations["y"] == selected["y"]) & (stations["x"] == selected["x"])
	pick = in_view & ~is_selected
	detail.scatter(stations["lon"][pick], stations["lat"][pick], s=14, c=colors["visible"], marker="o",
				   edgecolor="white", linewidths=0.4, transform=pc, zorder=3)
	# hollow star so the station's own pixel stays visible beneath it
	detail.scatter(selected["lon"], selected["lat"], s=320, marker="*", facecolor="none",
				   edgecolor="#263238", linewidth=1.0, transform=pc, zorder=5)
	grid = detail.gridlines(draw_labels=True, linewidth=0.3, color="#90a4ae", alpha=0.7,
							x_inline=False, y_inline=False)
	grid.top_labels = grid.right_labels = False
	grid.xlabel_style = grid.ylabel_style = {"size": 9}

	_draw_overview(overview, stations, np.zeros(stations["y"].size, bool), selected, detail_crs, half_m, colors)

	fig.suptitle(title, x=0.02, y=0.97, ha="left", fontsize=18, fontweight="bold", color="#23383a")
	if title2:
		fig.text(0.02, 0.932, title2, fontsize=13, fontweight="bold", color="#23383a", va="top")
	fig.text(0.02, 0.895 if title2 else 0.905, subtitle, fontsize=10.5, color="#405459", va="top")
	legend = [
		Line2D([0], [0], marker="o", linestyle="none", markersize=5, color=colors["visible"],
			   label=f"Station reporting at analysis hour ({stations['y'].size:,})"),
		Line2D([0], [0], marker="*", linestyle="none", markersize=15, markerfacecolor="none",
			   markeredgecolor="#263238", markeredgewidth=1.0, label=f"{station_label} ({selected['y']}, {selected['x']})"),
		Line2D([0], [0], color="#5d4037", lw=0.8, alpha=0.6,
			   label=f"Terrain height every {levels[1] - levels[0]:g} m"),
	]
	fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.56, 0.12), frameon=False, fontsize=10)
	os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
	fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
	plt.close(fig)
	return out_path


def slice_indices(lat, lon, y, x, along, half_width_km):
	"""Grid points nearest a line of constant latitude (along="lat") or longitude (along="lon")
	through grid point (y, x), within half_width_km of it.

	For a latitude slice each grid column contributes the row whose lat is closest to lat[y, x]
	(and vice versa for longitude), so the slice passes exactly through (y, x). Returns (ys, xs)
	ordered by increasing longitude (lat slice) or latitude (lon slice).
	"""
	height, width = lat.shape
	half_cells = int(np.ceil(half_width_km * 1.5 / GRID_SPACING_KM)) + 2
	rows = np.arange(max(y - half_cells, 0), min(y + half_cells + 1, height))
	cols = np.arange(max(x - half_cells, 0), min(x + half_cells + 1, width))
	if along == "lat":
		xs = cols
		ys = rows[np.argmin(np.abs(lat[np.ix_(rows, cols)] - lat[y, x]), axis=0)]
		order_key = lon[ys, xs]
	elif along == "lon":
		ys = rows
		dlon = (lon[np.ix_(rows, cols)] - lon[y, x] + 180) % 360 - 180
		xs = cols[np.argmin(np.abs(dlon), axis=1)]
		order_key = lat[ys, xs]
	else:
		raise ValueError(f"along must be 'lat' or 'lon', got {along!r}.")
	keep = haversine_km(lat[y, x], lon[y, x], lat[ys, xs], lon[ys, xs]) <= half_width_km
	ys, xs, order_key = ys[keep], xs[keep], order_key[keep]
	order = np.argsort(order_key)
	return ys[order], xs[order]


def plot_denial_slices(with_station, without_station, lat, lon, selected, obs, half_width_km, out_paths,
					   title, subtitle, units, stations=None, ges=None, anl=None,
					   with_label="With station", without_label="Station denied", obs_label="Station obs",
					   diff_label="With minus without"):
	"""Latitude and longitude slices through the denied station (out_paths = {"lat": path, "lon": path}).

	Top panel: field with and without the station along the slice (plus the station's obs) and, when given,
	the RTMA background (ges) and analysis (anl) fields as references; bottom panel: with minus without.
	Stations from load_stations lying on slice pixels are marked. with_label / without_label / obs_label rename the
	two runs and the observation in the legend and diff_label the bottom axis (the fake-station experiment uses them).
	"""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt

	y, x = selected["y"], selected["x"]
	station_pixels = set() if stations is None else set(zip(stations["y"].tolist(), stations["x"].tolist()))
	saved = {}
	for along, out_path in out_paths.items():
		ys, xs = slice_indices(lat, lon, y, x, along, half_width_km)
		if along == "lat":
			coord, centre, coord_label = lon[ys, xs], selected["lon"], "Longitude [deg E]"
			km_per_deg = np.pi / 180 * EARTH_RADIUS_KM * np.cos(np.radians(selected["lat"]))
			slice_label = f"latitude {selected['lat']:.4f}"
			dir_label = "east"
		else:
			coord, centre, coord_label = lat[ys, xs], selected["lat"], "Latitude [deg N]"
			km_per_deg = np.pi / 180 * EARTH_RADIUS_KM
			slice_label = f"longitude {selected['lon']:.4f}"
			dir_label = "north"
		on_slice_stations = np.array([(yy, xx) in station_pixels and (yy, xx) != (y, x) for yy, xx in zip(ys, xs)])
		with_vals, without_vals = with_station[ys, xs], without_station[ys, xs]
		diff = with_vals - without_vals

		fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True,
										  gridspec_kw={"height_ratios": (3, 2)})
		top.plot(coord, with_vals, color="#1f5f99", lw=1.6, label=with_label)
		top.plot(coord, without_vals, color="#d9822b", lw=1.6, ls="--", label=without_label)
		if ges is not None:
			top.plot(coord, ges[ys, xs], color="#7b1fa2", lw=1.2, ls="-.", label="RTMA background (ges)")
		if anl is not None:
			top.plot(coord, anl[ys, xs], color="#2e7d32", lw=1.2, ls=":", label="RTMA analysis")
		if np.isfinite(obs):
			top.scatter(centre, obs, s=150, marker="*", facecolor="#f7e27a", edgecolor="#263238", zorder=5,
						label=f"{obs_label} ({obs:.4g})")
		bottom.plot(coord, diff, color="#263238", lw=1.6)
		bottom.axhline(0, color="#90a4ae", lw=0.8)
		for ax in (top, bottom):
			ax.axvline(centre, color="#c83f40", lw=0.9, ls=":", zorder=0)
			if on_slice_stations.any():
				ax.scatter(coord[on_slice_stations], (with_vals if ax is top else diff)[on_slice_stations],
						   s=22, facecolor="white", edgecolor="#263238", zorder=4,
						   label="Other station on slice" if ax is top else None)
			ax.grid(alpha=0.3)
		top.set_ylabel(f"Analysis [{units}]")
		top.legend(fontsize=9, loc="best")
		top.set_title(f"Slice along {slice_label} (nearest grid point per "
					  f"{'column' if along == 'lat' else 'row'}), +-{half_width_km:g} km", fontsize=10)
		bottom.set_ylabel(f"{diff_label} [{units}]")
		bottom.set_xlabel(coord_label)
		secondary = top.secondary_xaxis("top", functions=(lambda c, c0=centre, k=km_per_deg: (c - c0) * k,
														   lambda d, c0=centre, k=km_per_deg: c0 + d / k))
		secondary.set_xlabel(f"Distance {dir_label} of station [km]", fontsize=9)
		fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color="#23383a")
		fig.text(0.01, 0.93, subtitle, fontsize=9, color="#405459", va="top")
		fig.tight_layout(rect=(0, 0, 1, 0.925))
		os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
		fig.savefig(out_path, dpi=150)
		plt.close(fig)
		saved[along] = out_path
	return saved


def _plot_scale(var):
	"""(scale, units) for plotting var."""
	return PLOT_UNITS.get(var, (1.0, UNITS.get(var, "")))


def _scatter_with_mean(ax, times, values, color, name):
	"""Small semi-transparent markers plus an unlabelled horizontal line at the time mean."""
	mean = float(np.nanmean(values))
	ax.scatter(times, values, s=3, alpha=0.4, color=color, linewidths=0, label=f"{name} (mean {mean:.3g})")
	ax.axhline(mean, color=color, lw=1.3, ls="--" if color == "k" else "-")


def plot_rmse_timeseries(model_stats, variables, output_dir):
	"""One PNG per variable with domain-average RMSE per hour (markers) and its time mean (line) for each model."""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import matplotlib.dates as mdates

	starts = [ds.time.values.min() for ds in model_stats.values()]
	ends = [ds.time.values.max() for ds in model_stats.values()]
	tag = (f"{np.datetime_as_string(min(starts), unit='h').replace('T', '_')}_"
		   f"{np.datetime_as_string(max(ends), unit='h').replace('T', '_')}")
	saved = []
	for var in variables:
		scale, units = _plot_scale(var)
		fig, ax = plt.subplots(figsize=(12, 4.5))
		for i, (model_name, ds) in enumerate(model_stats.items()):
			series = ds[f"rmse_{var}"]
			_scatter_with_mean(ax, series.time.values, series.values * scale, f"C{i}", model_label(model_name))
		ax.set_title(f"Domain-average RMSE: {var}")
		ax.set_xlabel("Valid time (UTC)")
		ax.set_ylabel(f"RMSE [{units}]")
		locator = mdates.AutoDateLocator()
		ax.xaxis.set_major_locator(locator)
		ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
		ax.grid(alpha=0.3)
		ax.legend(fontsize=8, markerscale=4)
		fig.tight_layout()
		path = os.path.join(plot_subdir(output_dir, RMSE_TIMESERIES_DIR), f"rmse_timeseries_{var}_{tag}.png")
		fig.savefig(path, dpi=150)
		plt.close(fig)
		saved.append(path)
	return saved


def plot_bar_charts(model_stats, variables, output_dir, mask=None, region=None):
	"""bar_chart_rmse_* and bar_chart_bias_* PNGs: one panel per variable, one bar per model, over all times and the whole domain.

	RMSE = sqrt(time mean of rmse_<var>^2), exact because every hour covers the same pixels; bias = domain mean of bias_<var>.
	With mask (bool grid) and region (a name such as "land" or "water") the same statistics are taken over the masked pixels only:
	bias = mean of bias_<var> there, RMSE = sqrt(mean of the pixelwise mse_<var> there) (equal to the domain formula for an
	all-True mask); the files are named bar_chart_{rmse,bias}_<region>_*.png.
	"""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	from matplotlib.patches import Patch

	first = next(iter(model_stats.values()))
	tag = f"{first.attrs['start_time']}_{first.attrs['end_time']}"
	names = list(model_stats)
	colors = [f"C{i}" for i in range(len(names))]
	if mask is None:
		stats = {
			"rmse": {var: [float(np.sqrt(np.mean(np.square(ds[f"rmse_{var}"].values, dtype=np.float64))))
							for ds in model_stats.values()] for var in variables},
			"bias": {var: [float(ds[f"bias_{var}"].mean(dtype=np.float64)) for ds in model_stats.values()]
					 for var in variables},
		}
		where, suffix = "Domain-average", ""
	else:
		mask = np.asarray(mask, dtype=bool)
		for name, ds in model_stats.items():
			if ds[f"bias_{variables[0]}"].shape != mask.shape:
				raise ValueError(f"The mask {mask.shape} does not match the stats grid of {name} "
								 f"{ds[f'bias_{variables[0]}'].shape}.")
			missing = [var for var in variables if f"mse_{var}" not in ds]
			if missing:
				raise KeyError(f"{name} has no mse_{missing[0]} (stats computed before the land/water split was added); "
							   "recompute it with --overwrite or get_or_compute_model_stats(need_mse=True).")
		stats = {
			"rmse": {var: [float(np.sqrt(ds[f"mse_{var}"].values[mask].mean(dtype=np.float64))) for ds in model_stats.values()]
					 for var in variables},
			"bias": {var: [float(ds[f"bias_{var}"].values[mask].mean(dtype=np.float64)) for ds in model_stats.values()]
					 for var in variables},
		}
		where = f"{region.capitalize()}-only average ({int(mask.sum()):,} pixels, {100 * mask.mean():.1f} % of the domain)"
		suffix = f"_{region}"
	saved = []
	for stat, label in (("rmse", f"{where} RMSE vs RTMA analysis"), ("bias", f"{where} bias vs RTMA analysis")):
		fig, axes = plt.subplots(1, len(variables), figsize=(3.2 * len(variables) + 1, 4.5), squeeze=False)
		for ax, var in zip(axes[0], variables):
			scale, units = _plot_scale(var)
			values = [value * scale for value in stats[stat][var]]
			bars = ax.bar(range(len(names)), values, color=colors)
			ax.bar_label(bars, fmt="%.3g", fontsize=8, padding=2)
			if stat == "bias":
				ax.axhline(0, color="k", lw=0.8)
			ax.margins(y=0.15)
			ax.set_xticks([])
			ax.set_title(var)
			ax.set_ylabel(f"{stat.upper() if stat == 'rmse' else 'Bias'} [{units}]")
			ax.grid(axis="y", alpha=0.3)
		fig.suptitle(f"{label}, {first.attrs['start_time']} to {first.attrs['end_time']} "
					 f"({int(first.n_samples)} hours)", fontsize=11)
		fig.legend(handles=[Patch(color=c, label=model_label(n)) for c, n in zip(colors, names)], loc="lower center",
				   ncol=min(len(names), 2), fontsize=8, frameon=False)
		fig.tight_layout(rect=(0, 0.06 * -(-len(names) // 2), 1, 1))
		path = os.path.join(plot_subdir(output_dir, BAR_CHART_DIR), f"bar_chart_{stat}{suffix}_{tag}.png")
		fig.savefig(path, dpi=150)
		plt.close(fig)
		saved.append(path)
	return saved


def load_land_mask(path, lat=None, lon=None):
	"""Land mask (bool, True = land; ocean and lakes are water) of the RTMA grid from the netCDF made by build_land_water_mask.py.
	If the file does not exist and lat/lon are given it is built (build_land_water_mask) and saved there. When lat/lon are given
	the grid of the mask is checked against them."""
	if not os.path.exists(path):
		if lat is None:
			raise FileNotFoundError(f"{path} not found; run build_land_water_mask.py.")
		print(f"Building the land/water mask {path} (Natural Earth 10 m polygons)")
		land = build_land_water_mask(lat, lon)
		os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
		xr.Dataset({"land": (("y", "x"), land.astype(np.uint8), {"long_name": "1 = land, 0 = ocean or lake"})}).to_netcdf(path)
	with xr.open_dataset(path) as ds:
		land = ds["land"].values.astype(bool)
		mask_lat = ds["lat"].values if "lat" in ds else None
	if lat is not None:
		if land.shape != np.shape(lat):
			raise ValueError(f"The land mask {land.shape} does not match the stats grid {np.shape(lat)}.")
		if mask_lat is not None and np.nanmax(np.abs(mask_lat - np.asarray(lat))) > 1e-3:
			raise ValueError(f"The latitudes of {path} differ from the stats grid; it was made for another grid.")
	return land


def plot_land_water_bar_charts(model_stats, variables, output_dir, land_mask):
	"""bar_chart_{rmse,bias}_{land,water}_[start]_[end].png (4 files): the bulk bar charts over land pixels only and over water
	pixels (ocean and lakes) only. Also prints, per model and variable, the check that the land and water mean squared errors
	recombine (area-weighted) into the whole-domain RMSE of the existing stats."""
	land_mask = np.asarray(land_mask, dtype=bool)
	worst = 0.0
	for name, ds in model_stats.items():
		for var in variables:
			mse = ds[f"mse_{var}"].values.astype(np.float64)
			combined = np.sqrt(land_mask.mean() * mse[land_mask].mean() + (~land_mask).mean() * mse[~land_mask].mean())
			domain = np.sqrt(np.mean(np.square(ds[f"rmse_{var}"].values, dtype=np.float64)))
			worst = max(worst, abs(combined / domain - 1))
	print(f"Land/water consistency: land + water MSE recombine to the domain RMSE within {worst:.2e} (relative)"
		  f"{'' if worst < 1e-3 else '  <-- CHECK'}")
	saved = []
	for region, mask in (("land", land_mask), ("water", ~land_mask)):
		saved += plot_bar_charts(model_stats, variables, output_dir, mask=mask, region=region)
	return saved


def plot_heldout_rmse_timeseries(ds, variables, output_dir, show_anl_panel=True):
	"""One PNG per variable: held-out station RMSE vs station obs, plus (optionally) vs RTMA analysis below."""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import matplotlib.dates as mdates

	tag = f"{ds.attrs['start_time']}_{ds.attrs['end_time']}"
	n_mean = float(ds.n_heldout.where(ds.n_heldout > 0).mean())
	saved = []
	for var in variables:
		scale, units = _plot_scale(var)
		panels = [(f"rmse_obs_{var}", "vs station observations")]
		if show_anl_panel:
			panels.append((f"rmse_anl_{var}", "vs RTMA analysis"))
		fig, axes = plt.subplots(len(panels), 1, figsize=(12, 4 * len(panels)), sharex=True, squeeze=False)
		axes = axes[:, 0]
		for ax, (name, label) in zip(axes, panels):
			for i, model in enumerate(ds[name].model.values):
				series = ds[name].sel(model=model)
				_scatter_with_mean(ax, series.time.values, series.values * scale, f"C{i}", model_label(model))
			ax.set_title(f"Held-out station RMSE {label}: {var}")
			ax.set_ylabel(f"RMSE [{units}]")
			ax.grid(alpha=0.3)
		ref = ds[f"rmse_rtma_anl_obs_{var}"]
		_scatter_with_mean(axes[0], ref.time.values, ref.values * scale, "k", "RTMA analysis")
		for ax in axes:
			ax.legend(fontsize=8, markerscale=4)
		locator = mdates.AutoDateLocator()
		axes[-1].xaxis.set_major_locator(locator)
		axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
		axes[-1].set_xlabel("Valid time (UTC)")
		# models are named in the legend; a model and its *_hold_out_obs run count once
		n_models = len({str(name).removesuffix(HOLDOUT_SUFFIX) for name in ds.model.values})
		fig.suptitle(f"{n_models} model{'s' if n_models != 1 else ''} compared  |  "
					 f"mean {n_mean:.0f} held-out stations/hour", fontsize=10)
		fig.tight_layout()
		path = os.path.join(plot_subdir(output_dir, RMSE_TIMESERIES_DIR), f"heldout_rmse_timeseries_{var}_{tag}.png")
		fig.savefig(path, dpi=150)
		plt.close(fig)
		saved.append(path)
	return saved


def plot_heldout_rmse_boxplots(ds, variables, output_dir):
	"""bar_chart_rmse_heldout_obs_<var>.png in output_dir/bar_charts: box-and-whisker plots of the held-out station RMSE.

	One figure per variable with a box per model and a last one for the RTMA analysis, all against the station observations at
	the held-out stations (rmse_obs_<var>, rmse_rtma_anl_obs_<var> of the held-out stats). A box is the distribution of the
	hourly RMSE (one value per hour, over that hour's held-out stations; hours without common held-out stations are left
	out), so no bootstrap is used: box 25-75 %, whiskers 2.5-97.5 % of the hourly values, diamond = their mean (the
	line in the held-out RMSE time series). Colours as in the RMSE bar charts, the RTMA analysis in the colour used for it in
	the correlation plots."""
	out_dir = plot_subdir(output_dir, BAR_CHART_DIR)
	n_mean = float(ds.n_heldout.where(ds.n_heldout > 0).mean())
	footnote = ("RMSE vs the station observations at the held-out stations, one value per hour "
				f"(mean {n_mean:.0f} stations/hour). Box: 25-75 %, whiskers: 2.5-97.5 % of the hourly values; "
				"diamond: their mean. No bootstrap.")
	saved = []
	for var in variables:
		scale, units = _plot_scale(var)
		series = []
		for m, model in enumerate(ds[f"rmse_obs_{var}"].model.values):
			values = ds[f"rmse_obs_{var}"].sel(model=model).values.astype(np.float64) * scale
			series.append((model_label(model), values, f"C{m}"))
		series.append(("RTMA analysis", ds[f"rmse_rtma_anl_obs_{var}"].values.astype(np.float64) * scale, CORR_REF_COLORS["anl"]))
		series = [(name, values[np.isfinite(values)], color) for name, values, color in series]
		series = [(name, values, float(values.mean()), color) for name, values, color in series]
		path = os.path.join(out_dir, f"bar_chart_rmse_heldout_obs_{var}.png")
		_plot_corr_boxes(series, f"$\\mathbf{{{var}}}$ (RMSE vs held-out station obs)", path, footnote,
						 ylabel=f"RMSE [{units}]", value_label="mean RMSE")
		saved.append(path)
	return saved


def plot_heldout_radial(ds, variables, output_dir):
	"""Per variable, two PNGs of RMSE vs distance from held-out stations:
	heldout_radial_obs_* (models and RTMA analysis vs station obs) and heldout_radial_anl_* (models vs RTMA analysis).
	"""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt

	tag = f"{ds.attrs['start_time']}_{ds.attrs['end_time']}"
	subtitle = (f"{int(ds.n_heldout.sum())} held-out station-hours, "
				f"{len(ds.attrs['holdout_models'].split(', '))} holdout model(s)")
	saved = []
	for var in variables:
		scale, units = _plot_scale(var)
		for kind, title in (("obs", "difference from held-out station observation"),
							("anl", "difference from RTMA analysis")):
			fig, ax = plt.subplots(figsize=(9, 5.5))
			field = ds[f"radial_rmse_{kind}_{var}"] * scale
			for model in field.model.values:
				ax.plot(ds.radius.values, field.sel(model=model).values, lw=1.4, marker=".", ms=4, label=model_label(model))
			if kind == "obs":
				ax.plot(ds.radius.values, ds[f"radial_rmse_rtma_anl_obs_{var}"].values * scale, "k--", lw=1.4,
						label="RTMA analysis")
			else:
				at_station = float(ds[f"radial_rmse_rtma_anl_obs_{var}"].isel(radius=0)) * scale
				ax.plot(0, at_station, "kD", ms=7, clip_on=False, zorder=5,
						label=f"RTMA analysis vs station obs, at station ({at_station:.3g})")
			ax.set_title(f"RMSE of {title} vs distance: {var}\n{subtitle}", fontsize=10)
			ax.set_xlabel("Distance from held-out station [km]")
			ax.set_ylabel(f"RMSE [{units}]")
			ax.set_xlim(0, float(ds.radius.max()))
			ax.grid(alpha=0.3)
			ax.legend(fontsize=8)
			fig.tight_layout()
			path = os.path.join(plot_subdir(output_dir, HELDOUT_RADIAL_DIR), f"heldout_radial_{kind}_{var}_{tag}.png")
			fig.savefig(path, dpi=150)
			plt.close(fig)
			saved.append(path)
	return saved


# ==================================================================================================================
# Correlation of the model output with the RTMA first guess (ges) and analysis (anl) over the whole domain and period
# ==================================================================================================================
# For every model, hour and variable the pass over the inference files stores the sufficient statistics of the
# Pearson correlation over ALL pixels of that hour for the pairs (model, ges), (model, anl) and (ges, anl):
# [sum x, sum y, sum x^2, sum y^2, sum x*y] (n = number of pixels). The statistics are additive, so the pooled
# all-pixel, all-hour correlation follows from their sum, and a block bootstrap over days only has to resample and add
# these small arrays (no further file reads). Sums are taken after subtracting one constant per variable and field
# (the first file's domain mean), which leaves the correlation unchanged but avoids cancellation.
# The RTMA first guess is not stored in the inference files; it is recovered as output - output_residual.
CORR_FIELDS = ("model", "ges", "anl")
CORR_PAIRS = (("model", "ges"), ("model", "anl"), ("ges", "anl"))
CORR_PAIR_NAMES = tuple(f"{a}-{b}" for a, b in CORR_PAIRS)
CORR_STAT_NAMES = ("sum_x", "sum_y", "sum_xx", "sum_yy", "sum_xy")


def _read_corr_fields(h5, var, path):
	for name in (f"output_{var}", f"output_residual_{var}", f"rtma_anl_{var}"):
		if name not in h5:
			raise KeyError(f"{path} is missing {name}.")
	model = h5[f"output_{var}"][...].astype(np.float64)
	ges = model - h5[f"output_residual_{var}"][...].astype(np.float64)
	anl = h5[f"rtma_anl_{var}"][...].astype(np.float64)
	return model, ges, anl


def _corr_shifts(path, variables):
	"""(n_variables, 3) domain means of (model, ges, anl) of one file, used as the constant shifts."""
	shifts = np.zeros((len(variables), len(CORR_FIELDS)))
	with h5py.File(path, "r") as h5:
		for v_idx, var in enumerate(variables):
			shifts[v_idx] = [field.mean() for field in _read_corr_fields(h5, var, path)]
	return shifts


def _pair_sums(flat):
	"""(3 pairs, 5) correlation sums of the flattened (shifted) fields {name: 1-D array} for the CORR_PAIRS."""
	total = {name: x.sum() for name, x in flat.items()}
	square = {name: x @ x for name, x in flat.items()}
	return np.array([(total[a], total[b], square[a], square[b], flat[a] @ flat[b]) for a, b in CORR_PAIRS])


def _corr_chunk(paths, variables, shifts, land_mask=None):
	"""(n_files, n_variables, 3 pairs, 5) correlation sums for a chunk of files. With land_mask (bool grid) also the sums over
	the land and over the water pixels, (n_files, n_variables, 2 regions [land, water], 3 pairs, 5); else that second item is None."""
	out = np.zeros((len(paths), len(variables), len(CORR_PAIRS), len(CORR_STAT_NAMES)))
	out_region = None
	if land_mask is not None:
		land_flat = np.asarray(land_mask, dtype=bool).ravel()
		regions = (land_flat, ~land_flat)
		out_region = np.zeros((len(paths), len(variables), len(regions), len(CORR_PAIRS), len(CORR_STAT_NAMES)))
	for f_idx, path in enumerate(paths):
		with h5py.File(path, "r") as h5:
			for v_idx, var in enumerate(variables):
				fields = dict(zip(CORR_FIELDS, _read_corr_fields(h5, var, path)))
				flat = {name: field.ravel() - shifts[v_idx, i] for i, (name, field) in enumerate(fields.items())}
				out[f_idx, v_idx] = _pair_sums(flat)
				if not np.isfinite(out[f_idx, v_idx]).all():
					raise ValueError(f"{path}: non-finite values in the {var} fields; model output is expected to be complete.")
				if out_region is not None:
					if land_flat.size != flat["model"].size:
						raise ValueError(f"{path}: the land mask ({land_flat.size} points) does not match the grid ({flat['model'].size}).")
					for r_idx, region in enumerate(regions):
						out_region[f_idx, v_idx, r_idx] = _pair_sums({name: x[region] for name, x in flat.items()})
	return out, out_region


def compute_correlation_stats(model_dir, times, variables=VARIABLES, num_workers=1, files_per_task=None, land_mask=None):
	"""Per-hour correlation sums (see CORR_PAIRS) of one model over the given times; with land_mask (bool grid, True = land) also
	the sums over land and over water pixels (corr_sums_region, n_pixels_region)."""
	paths = [model_file_path(model_dir, t) for t in times]
	variables = tuple(variables)
	shifts = _corr_shifts(paths[0], variables)
	with h5py.File(paths[0], "r") as h5:
		n_pixels = int(np.prod(h5[f"output_{variables[0]}"].shape))
	if files_per_task is None:
		files_per_task = max(1, min(50, -(-len(paths) // (4 * max(num_workers, 1)))))
	chunks = [paths[i:i + files_per_task] for i in range(0, len(paths), files_per_task)]
	name = os.path.basename(os.path.normpath(model_dir))
	parts = []
	if num_workers > 1:
		with ProcessPoolExecutor(num_workers, mp_context=mp.get_context("spawn")) as pool:
			# map preserves chunk order, keeping rows aligned with times
			results = pool.map(_corr_chunk, chunks, [variables] * len(chunks), [shifts] * len(chunks), [land_mask] * len(chunks))
			for done, result in enumerate(results, 1):
				parts.append(result)
				print(f"  {name} correlation sums: {min(done * files_per_task, len(paths))}/{len(paths)} files", flush=True)
	else:
		for done, chunk in enumerate(chunks, 1):
			parts.append(_corr_chunk(chunk, variables, shifts, land_mask))
			print(f"  {name} correlation sums: {min(done * files_per_task, len(paths))}/{len(paths)} files", flush=True)
	data_vars = {
		"corr_sums": xr.DataArray(
			np.concatenate([p[0] for p in parts], axis=0), dims=("time", "var", "pair", "stat"),
			attrs={"long_name": "Per-hour sums for the all-pixel Pearson correlation: sum x, sum y, sum x^2, "
								"sum y^2, sum x*y of the shifted fields"},
		),
		"shift": xr.DataArray(shifts, dims=("var", "field"), attrs={"long_name": "Constant subtracted before summing"}),
		"n_pixels": xr.DataArray(np.int64(n_pixels), attrs={"long_name": "Number of pixels per hour"}),
	}
	coords = {
		"time": np.array(times, dtype="datetime64[ns]"), "var": list(variables),
		"pair": list(CORR_PAIR_NAMES), "stat": list(CORR_STAT_NAMES), "field": list(CORR_FIELDS),
	}
	if land_mask is not None:
		n_land = int(np.count_nonzero(land_mask))
		data_vars["corr_sums_region"] = xr.DataArray(
			np.concatenate([p[1] for p in parts], axis=0), dims=("time", "var", "region", "pair", "stat"),
			attrs={"long_name": "Same sums as corr_sums over the land and over the water (ocean + lake) pixels only"},
		)
		data_vars["n_pixels_region"] = xr.DataArray(np.array([n_land, n_pixels - n_land], dtype=np.int64), dims=("region",),
													attrs={"long_name": "Number of land / water pixels per hour"})
		coords["region"] = ["land", "water"]
	return xr.Dataset(
		data_vars,
		coords=coords,
		attrs={
			"model_dir": os.path.abspath(model_dir),
			"definition": "model = output_<var>; ges = output_<var> - output_residual_<var>; anl = rtma_anl_<var>",
			"start_time": times[0].strftime(TIME_FORMAT),
			"end_time": times[-1].strftime(TIME_FORMAT),
			"n_files": len(paths),
		},
	)


def get_or_compute_correlation_stats(model_dir, times, output_dir, overwrite=False, **kwargs):
	"""Load the cached correlation sums of a model if they match the requested times and variables, else compute them.

	If kwargs contains land_mask the cache must also hold the land/water sums (corr_sums_region); a cache without them is
	recomputed (one more pass over the files), since the sums cannot be split afterwards."""
	model_name = os.path.basename(os.path.normpath(model_dir))
	variables = list(kwargs.get("variables", VARIABLES))
	out_path = os.path.join(output_dir, stats_filename(f"correlation_{model_name}", times[0], times[-1]))
	if os.path.exists(out_path) and not overwrite:
		cached = xr.load_dataset(out_path)
		same_times = np.array_equal(cached.time.values, np.array(times, dtype="datetime64[ns]"))
		has_regions = kwargs.get("land_mask") is None or "corr_sums_region" in cached
		if same_times and all(var in cached["var"].values for var in variables) and has_regions:
			print(f"Loading cached correlation sums: {out_path}")
			return model_name, cached.sel(var=variables)
		if same_times and not has_regions:
			print(f"Cached correlation sums of {model_name} lack the land/water sums; recomputing.")
	print(f"Computing correlation sums for {model_name} ({len(times)} files)")
	ds = compute_correlation_stats(model_dir, times, **kwargs)
	save_stats(ds, out_path)
	print(f"Saved {out_path}")
	return model_name, ds


def _corr_from_sums(sums, n):
	"""Pearson correlation from [..., 5] sums (CORR_STAT_NAMES order) and a broadcastable sample count n."""
	sx, sy, sxx, syy, sxy = (sums[..., k] for k in range(len(CORR_STAT_NAMES)))
	with np.errstate(invalid="ignore", divide="ignore"):
		return (sxy - sx * sy / n) / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))


def _bootstrap_blocks(times, n_boot, block_days, seed):
	"""Block structure shared by the correlation and RMSE bootstraps: (starts, weights, n_blocks).

	Hours (times, sorted) are grouped into consecutive blocks of block_days days; starts = index of each block's first hour;
	weights (n_boot, n_blocks) = how often each block is drawn in each replicate (n_blocks draws with replacement)."""
	day = (times.astype("datetime64[D]") - times[0].astype("datetime64[D]")).astype(np.int64)
	block = day // int(block_days)
	starts = np.flatnonzero(np.diff(block, prepend=block[0] - 1))  # times are sorted, so blocks are contiguous
	n_blocks = starts.size
	if n_blocks < 20:
		print(f"WARNING: only {n_blocks} bootstrap blocks; the resampled distribution is very coarse and the box widths "
			  "are not reliable. Use a longer period or shorter --corr_block_days.")
	rng = np.random.default_rng(seed)
	weights = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=n_boot).astype(np.float64)
	return starts, weights, int(n_blocks)


def _block_bootstrap(sums, n_t, times, n_boot, block_days, seed):
	"""Pooled correlation and its block-bootstrap distribution.

	sums = (K, T, V, P, 5) per-hour correlation sums, n_t = (K, T) samples behind each hour's sums, times = the T hours
	(sorted). Hours are grouped into consecutive blocks of block_days days; each replicate draws the same number of blocks
	with replacement and adds their sums. Replicate r uses the SAME blocks for every K, V and P. Returns point (K, V, P),
	boot (n_boot, K, V, P) and the number of blocks.
	"""
	starts, weights, n_blocks = _bootstrap_blocks(times, n_boot, block_days, seed)
	point = _corr_from_sums(sums.sum(axis=1), n_t.sum(axis=1)[:, None, None])
	block_sums = np.add.reduceat(sums, starts, axis=1)  # (K, n_blocks, V, P, 5)
	block_n = np.add.reduceat(n_t, starts, axis=1)  # (K, n_blocks)
	rep_sums = np.tensordot(weights, block_sums, axes=([1], [1]))  # (n_boot, K, V, P, 5)
	rep_n = weights @ block_n.T  # (n_boot, K)
	return point, _corr_from_sums(rep_sums, rep_n[:, :, None, None]), n_blocks


def rmse_bootstrap(model_stats, variables, n_boot=10000, block_days=1, seed=0, land_mask=None, region=None):
	"""Whole-period RMSE vs the RTMA analysis of every model and its block-bootstrap distribution.

	model_stats = {model name: dataset from compute_model_stats}; all must cover the same hours. The blocks are the same as in
	correlation_bootstrap for the same n_boot, block_days and seed. Per hour the squared error summed over the pixels is the
	per-hour mean squared error times the number of pixels; a replicate's RMSE is sqrt(sum over its drawn hours / (pixels x
	hours)). Whole domain (default) uses rmse_<var>(time); region = "land" or "water" uses mse_region_<var> (stats made with a
	land mask) and needs land_mask to count that region's pixels. Returns a dict with models, variables, point (model, var),
	boot (n_boot, model, var), region and n_pixels."""
	names = list(model_stats)
	times = model_stats[names[0]].time.values
	for name in names[1:]:
		if not np.array_equal(model_stats[name].time.values, times):
			raise ValueError(f"{name} does not cover the same hours as {names[0]}.")
	first = model_stats[names[0]]
	if region is None:
		mse = np.stack([[np.square(ds[f"rmse_{var}"].values.astype(np.float64)) for var in variables]
						for ds in model_stats.values()], axis=0)  # (M, V, T)
		n_pix = first[f"mae_{variables[0]}"].size
	else:
		if land_mask is None:
			raise ValueError("land_mask is needed to count the pixels of the region.")
		for name, ds in model_stats.items():
			if any(f"mse_region_{var}" not in ds for var in variables):
				raise KeyError(f"{name} has no per-hour land/water mean squared error; compute the stats with a land mask.")
		mse = np.stack([[ds[f"mse_region_{var}"].sel(region=region).values.astype(np.float64) for var in variables]
						for ds in model_stats.values()], axis=0)  # (M, V, T)
		land_mask = np.asarray(land_mask, dtype=bool)
		n_pix = int(land_mask.sum() if region == "land" else (~land_mask).sum())
	mse = np.moveaxis(mse, -1, 1)  # (M, T, V)
	starts, weights, n_blocks = _bootstrap_blocks(times, n_boot, block_days, seed)
	point = np.sqrt(mse.mean(axis=1))
	block_sums = np.add.reduceat(mse, starts, axis=1)  # (M, n_blocks, V), sums of per-hour mean squared errors
	block_hours = np.diff(np.append(starts, times.size)).astype(np.float64)
	rep_sums = np.tensordot(weights, block_sums, axes=([1], [1]))  # (n_boot, M, V)
	rep_hours = weights @ block_hours  # (n_boot,)
	boot = np.sqrt(rep_sums / rep_hours[:, None, None])
	return {"models": names, "variables": list(variables), "point": point, "boot": boot, "n_boot": int(n_boot),
			"block_days": int(block_days), "n_blocks": n_blocks, "n_hours": int(times.size), "region": region,
			"n_pixels": int(n_pix)}


def correlation_bootstrap(corr_stats, n_boot=10000, block_days=1, seed=0, region=None):
	"""Pooled all-pixel, all-hour correlation of every model and its block-bootstrap distribution.

	corr_stats = {model name: dataset from compute_correlation_stats}; all must cover the same hours (see
	_block_bootstrap; the resampled blocks are shared by all models). region = "land" or "water" restricts the correlation to
	those pixels (needs the datasets made with a land mask); the default is all pixels. Returns a dict with models,
	variables, pairs, region, point (model, var, pair) and boot (n_boot, model, var, pair).
	"""
	names = list(corr_stats)
	first = corr_stats[names[0]]
	times = first.time.values
	for name in names[1:]:
		if not np.array_equal(corr_stats[name].time.values, times):
			raise ValueError(f"{name} does not cover the same hours as {names[0]}.")
	variables = [str(v) for v in first["var"].values]
	if region is None:
		sums = np.stack([corr_stats[name]["corr_sums"].values for name in names])  # (M, T, V, P, 5)
		n_pix = np.array([int(corr_stats[name]["n_pixels"]) for name in names], dtype=np.float64)
	else:
		for name in names:
			if "corr_sums_region" not in corr_stats[name]:
				raise KeyError(f"{name} has no land/water correlation sums; compute them with a land mask.")
		sums = np.stack([corr_stats[name]["corr_sums_region"].sel(region=region).values for name in names])
		n_pix = np.array([int(corr_stats[name]["n_pixels_region"].sel(region=region)) for name in names], dtype=np.float64)
	point, boot, n_blocks = _block_bootstrap(sums, np.repeat(n_pix[:, None], times.size, axis=1), times, n_boot, block_days, seed)
	return {"models": names, "variables": variables, "pairs": list(CORR_PAIR_NAMES), "point": point, "boot": boot,
			"n_boot": int(n_boot), "block_days": int(block_days), "n_blocks": n_blocks, "n_hours": int(times.size),
			"region": region, "n_pixels": int(n_pix[0])}


def _plot_corr_boxes(series, title, path, footnote, ylabel="CORR", value_label="corr", value_fmt=".4f"):
	"""Box-and-whisker figure of bootstrap distributions; series = [(name, replicates, full-sample value, color)].

	Box 25-75 %, whiskers 2.5-97.5 %, diamond = full-sample value; the legend (below the axes, stacked) lists each box
	with its full-sample value (labelled value_label, formatted with value_fmt). Used for the correlation and RMSE plots.
	"""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	from matplotlib.patches import Patch
	from matplotlib.ticker import FormatStrFormatter, MaxNLocator

	quantiles = [np.percentile(s[1], [2.5, 25, 50, 75, 97.5]) for s in series]
	n_bars = len(series)
	# legend (stacked) and footnote go underneath the axes; the figure grows with the number of entries and the label length
	labels = [f"{s[0]} ({value_label}: {s[2]:{value_fmt}})" for s in series]
	fig_w = max(4.5, 0.9 * n_bars + 2.5, 0.075 * max(len(t) for t in labels) + 1.0)  # ~0.075 in/char at 9 pt
	foot_lines = textwrap.wrap(footnote, width=int(fig_w * 20))
	plot_h, legend_h, foot_h = 5.0, 0.2 * n_bars + 0.15, 0.11 * len(foot_lines) + 0.15
	fig_h = plot_h + legend_h + foot_h
	fig, ax = plt.subplots(figsize=(fig_w, fig_h))
	stats_list = [{"whislo": q[0], "q1": q[1], "med": q[2], "q3": q[3], "whishi": q[4], "fliers": []} for q in quantiles]
	parts = ax.bxp(stats_list, positions=np.arange(n_bars), widths=0.62, patch_artist=True, showfliers=False,
				   medianprops={"color": "k", "linewidth": 1.6}, whiskerprops={"color": "k", "linewidth": 1.2},
				   capprops={"color": "k", "linewidth": 1.2})
	for box, s in zip(parts["boxes"], series):
		box.set(facecolor=s[3], edgecolor="none")
	ax.plot(range(n_bars), [s[2] for s in series], "D", ms=4.5, mfc="white", mec="k", mew=0.9, zorder=5, ls="none")
	low, high = min(q[0] for q in quantiles), max(q[4] for q in quantiles)
	pad = 0.08 * ((high - low) or 1e-3)
	ax.set_ylim(low - pad, high + pad)
	ax.set_xlim(-0.7, n_bars - 0.3)
	ax.set_xticks([])
	ax.yaxis.set_major_locator(MaxNLocator(5))
	# enough decimals to tell neighbouring ticks apart (correlations are often ~0.998 +- 0.0005)
	y_lo, y_hi = ax.get_ylim()
	decimals = max(3, int(np.ceil(-np.log10((y_hi - y_lo) / 5))) + 1)
	ax.yaxis.set_major_formatter(FormatStrFormatter(f"%.{decimals}f"))
	ax.set_ylabel(ylabel, fontsize=12)
	ax.set_title(title, fontsize=14)
	for side in ("top", "right", "bottom"):
		ax.spines[side].set_visible(False)
	foot_frac, legend_frac = foot_h / fig_h, legend_h / fig_h
	fig.legend(handles=[Patch(color=s[3], label=t) for s, t in zip(series, labels)], loc="lower center", ncol=1,
			   frameon=False, fontsize=9, bbox_to_anchor=(0.5, foot_frac), handlelength=1.4)
	fig.text(0.5, 0.15 / fig_h, "\n".join(foot_lines), ha="center", va="bottom", fontsize=6.5, color="#555555")
	fig.tight_layout(rect=(0, foot_frac + legend_frac, 1, 1))
	fig.savefig(path, dpi=150)
	plt.close(fig)
	print(f"\n{os.path.basename(path)}: diamond value [2.5%, 97.5% quantile]")
	for s, q in zip(series, quantiles):
		print(f"  {s[0]:<60} {s[2]:.5f} [{q[0]:.5f}, {q[4]:.5f}]")


CORR_PALETTE = ["#8dd3c7", "#80b1d3", "#bebada", "#b3de69", "#fccde5", "#ccebc5", "#ffed6f", "#bc80bd"]
CORR_REF_COLORS = {"anl": "#fb8072", "ges": "#fdb462"}


def plot_correlation_bar_charts(boot, variables, output_dir):
	"""bar_chart_correlation_{ges,anl}_<var>.png in output_dir/bar_charts: box-and-whisker plots of the pooled correlation.

	One figure per reference field (RTMA ges or anl) and variable; a box per model (its correlation with the reference)
	plus a last box for the other RTMA field's correlation with the reference. A box is the block-bootstrap distribution
	of the all-pixel, all-hour correlation (see _plot_corr_boxes). If boot was made for a region (land or water) the figures are
	bar_chart_correlation_{ges,anl}_<region>_<var>.png and the correlation is over that region's pixels only.
	"""
	models, n_boot = boot["models"], boot["n_boot"]
	ges_anl = boot["pairs"].index("ges-anl")
	out_dir = plot_subdir(output_dir, BAR_CHART_DIR)
	region = boot.get("region")
	pixels = "all-pixel" if region is None else f"{region}-pixel"
	footnote = (f"Box: 25-75 %, whiskers: 2.5-97.5 % of {n_boot:,} block-bootstrap resamples ({boot['block_days']}-day blocks, "
				f"{boot['n_blocks']} blocks) of the {pixels}, all-hour correlation; diamond: full-sample value.")
	saved = []
	for ref, other in (("ges", "anl"), ("anl", "ges")):
		pair = boot["pairs"].index(f"model-{ref}")
		for var in variables:
			v = boot["variables"].index(var)
			series = [(model_label(name), boot["boot"][:, m, v, pair], boot["point"][m, v, pair], CORR_PALETTE[m % len(CORR_PALETTE)])
					  for m, name in enumerate(models)]
			# the other RTMA field's correlation with the reference does not depend on the model
			series.append((f"RTMA {other}", boot["boot"][:, 0, v, ges_anl], boot["point"][0, v, ges_anl], CORR_REF_COLORS[other]))
			path = os.path.join(out_dir, f"bar_chart_correlation_{ref}{'' if region is None else '_' + region}_{var}.png")
			area = "" if region is None else f"{region}-only "
			_plot_corr_boxes(series, f"$\\mathbf{{{var}}}$ ({area}correlation with RTMA {ref})", path, footnote)
			saved.append(path)
	return saved


def plot_rmse_boxplots(boot, output_dir):
	"""bar_chart_rmse_bootstrap[_<region>]_<var>.png in output_dir/bar_charts: box-and-whisker plots of the whole-period RMSE.

	One figure per variable with a box per model (the colours of the RMSE bar charts); a box is the block-bootstrap distribution
	of the all-hour RMSE vs the RTMA analysis from rmse_bootstrap (same blocks as the correlation boxes, layout of
	_plot_corr_boxes). If boot was made for a region (land or water) the figures carry the region in the file name and title."""
	models, n_boot = boot["models"], boot["n_boot"]
	region = boot.get("region")
	out_dir = plot_subdir(output_dir, BAR_CHART_DIR)
	area = "domain" if region is None else f"{region}-pixel ({boot['n_pixels']:,} pixels)"
	footnote = (f"Box: 25-75 %, whiskers: 2.5-97.5 % of {n_boot:,} block-bootstrap resamples ({boot['block_days']}-day blocks, "
				f"{boot['n_blocks']} blocks) of the {area} RMSE vs the RTMA analysis over {boot['n_hours']:,} hours; "
				"diamond: full-sample value.")
	saved = []
	for v, var in enumerate(boot["variables"]):
		scale, units = _plot_scale(var)
		series = [(model_label(name), boot["boot"][:, m, v] * scale, boot["point"][m, v] * scale, f"C{m}") for m, name in enumerate(models)]
		path = os.path.join(out_dir, f"bar_chart_rmse_bootstrap{'' if region is None else '_' + region}_{var}.png")
		where = "" if region is None else f"{region}-only "
		_plot_corr_boxes(series, f"$\\mathbf{{{var}}}$ ({where}RMSE vs RTMA analysis)", path, footnote,
						 ylabel=f"RMSE [{units}]", value_label="RMSE")
		saved.append(path)
	return saved


# Correlation of every model, the RTMA first guess and the RTMA analysis with the station observations at the stations
# held out in the *_hold_out_obs models (the same stations as the held-out RMSE stats: held out in EVERY holdout model
# at the analysis hour). Per hour and variable the five correlation sums are stored for each series (sums over that hour's
# stations; no shift is used because the sums are float64 and the user's numerics test showed raw sums are accurate to
# ~1e-14), so the pooled station-hour correlation and its block bootstrap follow from them without re-reading files.
HELDOUT_CORR_REFS = ("RTMA ges", "RTMA anl")
HELDOUT_CORR_BAR_PREFIX = "bar_chart_correlation_heldout_obs"


def _corr_sums_1d(x, y):
	x = np.asarray(x, dtype=np.float64)
	y = np.asarray(y, dtype=np.float64)
	return x.sum(), y.sum(), x @ x, y @ y, x @ y


def _heldout_corr_chunk(times, model_dirs, holdout_dirs, variables):
	"""(n_times, n_variables, n_models + 2, 5) sums vs station obs at the held-out stations, and (n_times,) station counts."""
	n_series = len(model_dirs) + len(HELDOUT_CORR_REFS)
	out = np.zeros((len(times), len(variables), n_series, len(CORR_STAT_NAMES)))
	n_stations = np.zeros(len(times), dtype=np.int64)
	for t_idx, file_time in enumerate(times):
		common = None
		for holdout_dir in holdout_dirs:
			path = model_file_path(holdout_dir, file_time)
			with h5py.File(path, "r") as h5:
				if "held_out_obs" not in h5:
					raise KeyError(f"{path} is missing held_out_obs.")
				held = h5["held_out_obs"][-1].astype(bool)  # last obs_time_window entry is the analysis hour
			common = held if common is None else common & held
		idx = np.flatnonzero(common)
		n_stations[t_idx] = idx.size
		if idx.size == 0:
			continue
		for m_idx, model_dir in enumerate(model_dirs):
			path = model_file_path(model_dir, file_time)
			with h5py.File(path, "r") as h5:
				for v_idx, var in enumerate(variables):
					for name in (f"output_{var}", f"output_residual_{var}", f"obs_{var}", f"rtma_anl_{var}"):
						if name not in h5:
							raise KeyError(f"{path} is missing {name}.")
					obs = h5[f"obs_{var}"][-1].ravel()[idx].astype(np.float64)
					output = h5[f"output_{var}"][...].ravel()[idx].astype(np.float64)
					if not (np.isfinite(obs).all() and np.isfinite(output).all()):
						raise ValueError(f"{path}: non-finite obs_{var} or output_{var} at held-out station(s); "
										 "were the models run on different input files?")
					out[t_idx, v_idx, m_idx] = _corr_sums_1d(output, obs)
					if m_idx == 0:
						# RTMA fields do not depend on the model; the first guess is output - output_residual
						residual = h5[f"output_residual_{var}"][...].ravel()[idx].astype(np.float64)
						anl = h5[f"rtma_anl_{var}"][...].ravel()[idx].astype(np.float64)
						out[t_idx, v_idx, len(model_dirs)] = _corr_sums_1d(output - residual, obs)
						out[t_idx, v_idx, len(model_dirs) + 1] = _corr_sums_1d(anl, obs)
	return out, n_stations


def compute_heldout_correlation_stats(model_dirs, times, variables=VARIABLES, num_workers=1):
	"""Per-hour correlation sums vs station obs at the held-out stations for every model, RTMA ges and RTMA anl."""
	holdout_dirs = [d for d in model_dirs if os.path.normpath(d).endswith(HOLDOUT_SUFFIX)]
	if not holdout_dirs:
		raise ValueError(f"No model directory ends with {HOLDOUT_SUFFIX}.")
	variables = tuple(variables)
	times_per_task = max(1, -(-len(times) // (4 * max(num_workers, 1))))
	chunks = [times[i:i + times_per_task] for i in range(0, len(times), times_per_task)]
	parts = []
	if num_workers > 1:
		with ProcessPoolExecutor(num_workers, mp_context=mp.get_context("spawn")) as pool:
			results = pool.map(_heldout_corr_chunk, chunks, [model_dirs] * len(chunks), [holdout_dirs] * len(chunks),
							   [variables] * len(chunks))
			for done, result in enumerate(results, 1):
				parts.append(result)
				print(f"  held-out correlation sums: {min(done * times_per_task, len(times))}/{len(times)} times", flush=True)
	else:
		for done, chunk in enumerate(chunks, 1):
			parts.append(_heldout_corr_chunk(chunk, model_dirs, holdout_dirs, variables))
			print(f"  held-out correlation sums: {min(done * times_per_task, len(times))}/{len(times)} times", flush=True)
	sums = np.concatenate([part[0] for part in parts], axis=0)
	n_stations = np.concatenate([part[1] for part in parts])
	if (n_stations == 0).any():
		print(f"WARNING: {np.count_nonzero(n_stations == 0)} time(s) have no common held-out stations (not in the correlation).")
	series = [os.path.basename(os.path.normpath(d)) for d in model_dirs] + list(HELDOUT_CORR_REFS)
	return xr.Dataset(
		{
			"corr_sums": xr.DataArray(
				sums, dims=("time", "var", "series", "stat"),
				attrs={"long_name": "Per-hour sums for the Pearson correlation of each series with the station obs at the "
									"held-out stations: sum x, sum y, sum x^2, sum y^2, sum x*y (y = obs)"},
			),
			"n_heldout": xr.DataArray(n_stations, dims=("time",), attrs={
				"long_name": "Number of stations held out in every holdout model at the analysis hour"}),
		},
		coords={"time": np.array(times, dtype="datetime64[ns]"), "var": list(variables), "series": series,
				"stat": list(CORR_STAT_NAMES)},
		attrs={
			"holdout_models": ", ".join(os.path.basename(os.path.normpath(d)) for d in holdout_dirs),
			"station_definition": "held_out_obs at the analysis hour (last obs_time_window entry), "
								  "intersected across holdout models",
			"definition": "model = output_<var>; RTMA ges = output_<var> - output_residual_<var>; RTMA anl = rtma_anl_<var>; "
						  "obs = obs_<var> at the analysis hour",
			"start_time": times[0].strftime(TIME_FORMAT),
			"end_time": times[-1].strftime(TIME_FORMAT),
		},
	)


def get_or_compute_heldout_correlation_stats(model_dirs, times, output_dir, overwrite=False, **kwargs):
	"""Load correlation_heldout_obs_[start]_[end].nc if it matches the requested models, times and variables, else compute."""
	out_path = os.path.join(output_dir, stats_filename("correlation_heldout_obs", times[0], times[-1]))
	series = [os.path.basename(os.path.normpath(d)) for d in model_dirs] + list(HELDOUT_CORR_REFS)
	variables = list(kwargs.get("variables", VARIABLES))
	if os.path.exists(out_path) and not overwrite:
		cached = xr.load_dataset(out_path)
		same_times = np.array_equal(cached.time.values, np.array(times, dtype="datetime64[ns]"))
		if same_times and list(cached.series.values) == series and all(var in cached["var"].values for var in variables):
			print(f"Loading cached held-out correlation sums: {out_path}")
			return cached.sel(var=variables)
	print(f"Computing held-out station correlation sums for {len(model_dirs)} models ({len(times)} times)")
	ds = compute_heldout_correlation_stats(model_dirs, times, **kwargs)
	save_stats(ds, out_path)
	print(f"Saved {out_path}")
	return ds


def heldout_correlation_bootstrap(ds, n_boot=10000, block_days=1, seed=0):
	"""Pooled (all held-out station-hours) correlation with the station obs of every series and its block bootstrap.

	ds = dataset from compute_heldout_correlation_stats. Returns a dict with series, variables, point (var, series),
	boot (n_boot, var, series) and the bookkeeping used in the plot footnote (see _block_bootstrap).
	"""
	times = ds.time.values
	sums = ds["corr_sums"].values[None]  # (1, T, V, S, 5)
	n_t = ds["n_heldout"].values.astype(np.float64)[None]  # (1, T)
	point, boot, n_blocks = _block_bootstrap(sums, n_t, times, n_boot, block_days, seed)
	return {"series": [str(s) for s in ds["series"].values], "variables": [str(v) for v in ds["var"].values],
			"point": point[0], "boot": boot[:, 0], "n_boot": int(n_boot), "block_days": int(block_days),
			"n_blocks": n_blocks, "n_hours": int(times.size), "n_station_hours": int(n_t.sum()),
			"mean_stations": float(n_t.sum() / max(np.count_nonzero(n_t), 1))}


def plot_heldout_correlation_bar_charts(boot, variables, output_dir):
	"""bar_chart_correlation_heldout_obs_<var>.png in output_dir/bar_charts.

	Box-and-whisker plots (same layout as plot_correlation_bar_charts) of the correlation with the station observations
	at the held-out stations, pooled over all held-out station-hours: a box per model, then RTMA ges and RTMA anl. The
	boxes are the block-bootstrap distributions; the same resampled blocks are used for every box.
	"""
	out_dir = plot_subdir(output_dir, BAR_CHART_DIR)
	n_models = len(boot["series"]) - len(HELDOUT_CORR_REFS)
	footnote = (f"Pearson correlation with the observations at the held-out stations, pooled over {boot['n_station_hours']:,} "
				f"station-hours (mean {boot['mean_stations']:.0f} stations/hour). Box: 25-75 %, whiskers: 2.5-97.5 % of "
				f"{boot['n_boot']:,} block-bootstrap resamples ({boot['block_days']}-day blocks, {boot['n_blocks']} blocks); "
				"diamond: full-sample value.")
	saved = []
	for var in variables:
		v = boot["variables"].index(var)
		series = []
		for s_idx, name in enumerate(boot["series"]):
			if s_idx < n_models:
				color = CORR_PALETTE[s_idx % len(CORR_PALETTE)]
			else:
				color = CORR_REF_COLORS[name.split()[-1]]
			series.append((model_label(name), boot["boot"][:, v, s_idx], boot["point"][v, s_idx], color))
		path = os.path.join(out_dir, f"{HELDOUT_CORR_BAR_PREFIX}_{var}.png")
		_plot_corr_boxes(series, f"$\\mathbf{{{var}}}$ (correlation with held-out station obs)", path, footnote)
		saved.append(path)
	return saved


# ==================================================================================================================
# Oklahoma Mesonet observations (ioda_msonet.nc)
#
# Structure of ioda_msonet.nc (one file per RTMA cycle hour H, <root>/rtma.YYYYMMDD/HH/ioda_bufr/det/; IODA ObsGroup, one
# dimension "Location"; ~230k-500k rows, all mesonet providers of CONUS together):
#   MetaData/dataProviderOrigin  provider tag (string): "OK-Meso" is the Oklahoma Mesonet (~107 stations per file, no
#                                other provider uses the tag; MesoWest/SYNOPTIC/HADS sites in Oklahoma are NOT Mesonet)
#   MetaData/stationIdentification  4-letter Mesonet station ID ("BURN", "IDAB", ...)
#   MetaData/latitude, longitude    degrees; longitude is 0-360 (Oklahoma is 257-265.4 E)
#   MetaData/dateTime               seconds since 1970-01-01 UTC (int64)
#   MetaData/stationElevation       m; MetaData/height is the sensor height/elevation (equal to station elevation for T/q)
#   ObsValue/{airTemperature [K], specificHumidity [kg/kg], windEastward, windNorthward [m/s], dewpointTemperature [K]}
#   QualityMarker/<same names>      prepbufr quality markers (Oklahoma rows: 2, a few 3); fill value 2147483647
# Each station-time is split over TWO rows: one holds airTemperature, specificHumidity (and dewpoint), the other holds the
# winds; the missing entries of each row are the fill value. Reports come every ~15 min (xx:35, xx:50, xx:05 (:04:59), xx:20
# (:19:59)), i.e. the file of hour H holds times from about H-25 min to H+20 min (3 or 4 report times, depending on latency).
# The dataset builder (data_preparation_ges) reads the files of hours H, H-1, H-2, merges the two rows per station-time
# (groupby first), requires T, q, u and v to ALL have quality marker in {0, 1, 2, 3}, snaps the station to the nearest RTMA
# pixel (<= 10 km), keeps for every pixel and target hour (ceil of the report time) the report closest to the hour within
# 30 min BEFORE it, and converts T to deg C.
# ==================================================================================================================
MESONET_IODA_ROOT = "/scratch4/BMC/wrfruc/Micah.Craine/adaf_3yr/ioda/com/rtma/v2.1.4"
MESONET_FILENAME = "ioda_msonet.nc"
OK_MESONET_PROVIDER = "OK-Meso"
MESONET_CHANNELS = {"airTemperature": "t", "specificHumidity": "q", "windEastward": "u10", "windNorthward": "v10"}
MESONET_GOOD_QM = (0, 1, 2, 3)  # same set the dataset builder accepts
MESONET_QM_FILLVALUE = 2147483647
MESONET_FLOAT_FILLVALUE = 1e36  # fill is 3.4e38; anything above this is missing
MESONET_TIME_FILLVALUE = np.iinfo(np.int64).max


def mesonet_file_path(cycle_time, ioda_root=MESONET_IODA_ROOT):
	"""ioda_msonet.nc of the RTMA cycle hour cycle_time (datetime)."""
	return os.path.join(ioda_root, f"rtma.{cycle_time:%Y%m%d}", f"{cycle_time:%H}", "ioda_bufr", "det", MESONET_FILENAME)


def _read_string_column(dataset):
	"""A variable-length string dataset as an array of str (h5py returns bytes unless asstr is used)."""
	return np.asarray(dataset.asstr()[:], dtype=object)


def load_ok_mesonet_file(path, provider=OK_MESONET_PROVIDER, screen_qm=True, good_qm=MESONET_GOOD_QM):
	"""Oklahoma Mesonet observations of one ioda_msonet.nc as a DataFrame, one row per station and report time.

	Columns: station (ID), lat, lon (0-360), obs_time (UTC datetime64), elevation (m), t (K), q (kg/kg), u10, v10 (m/s),
	t_qm, q_qm, u10_qm, v10_qm (Int32; <NA> where the variable was not reported) -- raw file units, NOT the dataset's
	deg C. The two file rows of a station-time (T/q row and wind row) are merged with groupby first, as in the dataset
	builder. With screen_qm (default) rows where any of the four variables lacks a quality marker in good_qm are dropped,
	which is the dataset builder's rule; with screen_qm=False all merged rows are returned with their markers.
	Only the provider rows are read beyond the (cheap) provider column, so this is fast even for the 500k-row files.
	"""
	import pandas as pd

	with h5py.File(path, "r") as f:
		rows = np.flatnonzero(_read_string_column(f["MetaData/dataProviderOrigin"]) == provider)
		if rows.size == 0:
			return pd.DataFrame(columns=["station", "lat", "lon", "obs_time", "elevation",
										 *MESONET_CHANNELS.values(), *(f"{v}_qm" for v in MESONET_CHANNELS.values())])
		d = {
			"station": _read_string_column(f["MetaData/stationIdentification"])[rows],
			"lat": f["MetaData/latitude"][...][rows].astype(np.float64),
			"lon": f["MetaData/longitude"][...][rows].astype(np.float64),
			"elevation": f["MetaData/stationElevation"][...][rows].astype(np.float64),
		}
		seconds = f["MetaData/dateTime"][...][rows]
		d["obs_time"] = pd.to_datetime(np.where(seconds == MESONET_TIME_FILLVALUE, np.nan, seconds), unit="s", errors="coerce")
		for long_name, short in MESONET_CHANNELS.items():
			value = f[f"ObsValue/{long_name}"][...][rows].astype(np.float64)
			d[short] = np.where(value > MESONET_FLOAT_FILLVALUE, np.nan, value)
			qm_name = f"QualityMarker/{long_name}"
			qm = f[qm_name][...][rows].astype(np.float64) if qm_name in f else np.full(rows.size, np.nan)
			d[f"{short}_qm"] = np.where(qm == MESONET_QM_FILLVALUE, np.nan, qm)
	df = pd.DataFrame(d).dropna(subset=["obs_time"])
	merged = df.groupby(["station", "lat", "lon", "obs_time"], as_index=False, dropna=False).first()
	qm_cols = [f"{short}_qm" for short in MESONET_CHANNELS.values()]
	if screen_qm:
		merged = merged[merged[qm_cols].isin(good_qm).all(axis=1)]
	merged[qm_cols] = merged[qm_cols].astype("Int32")
	return merged.sort_values(["obs_time", "station"]).reset_index(drop=True)


def load_ok_mesonet_window(cycle_time, n_hours=3, ioda_root=MESONET_IODA_ROOT, **kwargs):
	"""Oklahoma Mesonet reports of the files of hours cycle_time, cycle_time-1h, ... (n_hours files, like the dataset
	builder's obs window), concatenated and de-duplicated. Missing files raise FileNotFoundError."""
	import pandas as pd

	frames = []
	for hour_offset in range(n_hours):
		path = mesonet_file_path(cycle_time - timedelta(hours=hour_offset), ioda_root)
		if not os.path.exists(path):
			raise FileNotFoundError(path)
		frames.append(load_ok_mesonet_file(path, **kwargs))
	df = pd.concat(frames, ignore_index=True)
	return df.drop_duplicates(subset=["station", "obs_time"]).sort_values(["obs_time", "station"]).reset_index(drop=True)


def summarize_ok_mesonet_file(path):
	"""Counts for one file: (station table, summary dict). The station table has one row per station that reported, with
	its coordinates/elevation and its number of report times before and after the quality-marker screen."""
	import pandas as pd

	raw = load_ok_mesonet_file(path, screen_qm=False)
	good = load_ok_mesonet_file(path, screen_qm=True)
	n_good = good.groupby("station").size()
	stations = raw.groupby("station").agg(lat=("lat", "first"), lon=("lon", "first"), elevation=("elevation", "first"),
										  n_reports=("obs_time", "size"))
	stations["n_good"] = n_good.reindex(stations.index).fillna(0).astype(int)
	summary = {
		"n_stations": int(stations.shape[0]),
		"n_reports": int(raw.shape[0]),
		"n_reports_good_qm": int(good.shape[0]),
		"n_report_times": int(raw["obs_time"].nunique()),
		"first_obs_time": raw["obs_time"].min() if len(raw) else pd.NaT,
		"last_obs_time": raw["obs_time"].max() if len(raw) else pd.NaT,
	}
	return stations.reset_index(), summary


# ------------------------------------------------------------------------------------------------------------------
# Mesonet obs vs RTMA ges / RTMA anl / model output, with no intermediate station dataset: the stations are snapped to
# grid pixels once (same rule as the dataset builder), then for every hour only the Mesonet file(s) and a small window
# of each inference file around Oklahoma are read, and the values at the station pixels are stored in one small
# "pairs" file (obs, every source, input/held-out flags) from which the statistics and plots are made.
# ------------------------------------------------------------------------------------------------------------------
MESONET_MAX_DIST_KM = 10.0  # the dataset builder rejects stations further than this from the nearest pixel
MESONET_MAX_AGE_MIN = 30  # ... and reports older than this before the hour (PAST_OBS_ONLY, THRESHOLD_MINS)
MESONET_RTMA_SOURCES = ("RTMA ges", "RTMA anl")
# Crude per-variable QC of the Mesonet reports: a report is dropped for a variable when it differs from the RTMA analysis at
# the station pixel by more than this (t in deg C, q in kg/kg: 2 g/kg, winds in m/s). Only that variable's reading is
# dropped; the same station-hour's other variables are kept.
MESONET_QC_THRESHOLDS = {"t": 5.0, "q": 0.002, "u10": 5.0, "v10": 5.0}


def select_report_for_hour(df, hour, max_age_min=MESONET_MAX_AGE_MIN):
	"""One report per station for the analysis hour: the latest report within max_age_min BEFORE the hour (inclusive),
	which is what the dataset builder keeps (ceil of the report time = hour, closest to it). Adds age_min."""
	import pandas as pd

	if df.empty:
		return df.assign(age_min=pd.Series(dtype=float))
	age = pd.Timestamp(hour) - df["obs_time"]
	keep = (age >= pd.Timedelta(0)) & (age <= pd.Timedelta(minutes=max_age_min))
	sel = df[keep].assign(age_min=age[keep].dt.total_seconds() / 60.0)
	return sel.sort_values(["station", "age_min"]).drop_duplicates("station", keep="first").reset_index(drop=True)


def mesonet_station_pixels(stations, lat2d, lon2d, max_dist_km=MESONET_MAX_DIST_KM):
	"""Nearest grid pixel of every station (DataFrame with station, lat, lon). Like assign_closest_with_threshold of the
	dataset builder: nearest in (lat, lon) degree space with longitudes mod 360, stations further than max_dist_km
	(~111 km/deg) from the nearest pixel are dropped. Adds y, x, dist_km, pixel_lat, pixel_lon."""
	from scipy.spatial import KDTree

	lat2d, lon2d = np.asarray(lat2d, dtype=np.float64), np.asarray(lon2d, dtype=np.float64) % 360.0
	tree = KDTree(np.column_stack([lat2d.ravel(), lon2d.ravel()]))
	dist_deg, idx = tree.query(np.column_stack([stations["lat"].to_numpy(), stations["lon"].to_numpy() % 360.0]))
	y, x = np.unravel_index(idx, lat2d.shape)
	out = stations.assign(y=y, x=x, pixel_lat=lat2d[y, x], pixel_lon=lon2d[y, x])
	out["dist_km"] = haversine_km(out["lat"], out["lon"] % 360.0, out["pixel_lat"], out["pixel_lon"])
	return out[dist_deg <= max_dist_km / 111.0].reset_index(drop=True)


def _mesonet_pairs_chunk(times, model_dirs, ioda_root, stations, variables):
	"""(obs, age, values) for a chunk of hours; see compute_mesonet_pairs for the layout."""
	import pandas as pd

	n_t, n_m, n_s, n_v = len(times), len(model_dirs), len(stations), len(variables)
	obs = np.full((n_t, n_s, n_v), np.nan)
	age = np.full((n_t, n_s), np.nan)
	values = np.full((n_t, n_m + len(MESONET_RTMA_SOURCES), n_s, n_v), np.nan)
	y, x = stations["y"].to_numpy(), stations["x"].to_numpy()
	y0, y1, x0, x1 = y.min(), y.max() + 1, x.min(), x.max() + 1  # only this window of each file is read
	ly, lx = y - y0, x - x0
	names = list(stations["station"])
	for t_idx, hour in enumerate(times):
		frames = [load_ok_mesonet_file(path) for path in
				  (mesonet_file_path(hour - timedelta(hours=h), ioda_root) for h in (0, 1)) if os.path.exists(path)]
		if frames:
			report = select_report_for_hour(pd.concat(frames, ignore_index=True), hour).set_index("station").reindex(names)
			for v_idx, var in enumerate(variables):
				obs[t_idx, :, v_idx] = report[var].to_numpy(dtype=np.float64) - (273.15 if var == "t" else 0.0)  # K -> deg C
			age[t_idx] = report["age_min"].to_numpy(dtype=np.float64)
		for m_idx, model_dir in enumerate(model_dirs):
			path = model_file_path(model_dir, hour)
			with h5py.File(path, "r") as h5:
				for v_idx, var in enumerate(variables):
					out = h5[f"output_{var}"][y0:y1, x0:x1][ly, lx].astype(np.float64)
					values[t_idx, m_idx, :, v_idx] = out
					if m_idx == 0:
						residual = h5[f"output_residual_{var}"][y0:y1, x0:x1][ly, lx].astype(np.float64)
						values[t_idx, n_m, :, v_idx] = out - residual  # RTMA first guess
						values[t_idx, n_m + 1, :, v_idx] = h5[f"rtma_anl_{var}"][y0:y1, x0:x1][ly, lx]
	return obs, age, values


def compute_mesonet_pairs(model_dirs, times, stations, variables=VARIABLES, ioda_root=MESONET_IODA_ROOT, num_workers=1):
	"""Mesonet obs and every source's value at the station pixels, for every analysis hour.

	stations = DataFrame from mesonet_station_pixels. Dataset dims: time, station, var, source (the models in the given
	order, then RTMA ges and RTMA anl) and model. Variables: obs (deg C for t, kg/kg for q, m/s), obs_age_min,
	value (the source's value at the station's pixel, same units). obs is NaN where a station
	has no usable report within MESONET_MAX_AGE_MIN before the hour.
	"""
	variables = tuple(variables)
	times_per_task = max(1, -(-len(times) // (4 * max(num_workers, 1))))
	chunks = [times[i:i + times_per_task] for i in range(0, len(times), times_per_task)]
	args = [(chunk, model_dirs, ioda_root, stations, variables) for chunk in chunks]
	parts = []
	if num_workers > 1:
		with ProcessPoolExecutor(num_workers, mp_context=mp.get_context("spawn")) as pool:
			for done, result in enumerate(pool.map(_mesonet_pairs_chunk, *zip(*args)), 1):
				parts.append(result)
				print(f"  Mesonet pairs: {min(done * times_per_task, len(times))}/{len(times)} times", flush=True)
	else:
		for done, arg in enumerate(args, 1):
			parts.append(_mesonet_pairs_chunk(*arg))
			print(f"  Mesonet pairs: {min(done * times_per_task, len(times))}/{len(times)} times", flush=True)
	obs, age, values = (np.concatenate([p[i] for p in parts], axis=0) for i in range(3))
	model_names = [os.path.basename(os.path.normpath(d)) for d in model_dirs]
	return xr.Dataset(
		{
			"obs": xr.DataArray(obs.astype(np.float32), dims=("time", "station", "var"),
								attrs={"long_name": "Oklahoma Mesonet report used for the hour (t in deg C, q in kg/kg, winds in m/s)"}),
			"obs_age_min": xr.DataArray(age.astype(np.float32), dims=("time", "station"),
										attrs={"long_name": "Minutes between the report and the analysis hour"}),
			"value": xr.DataArray(values.astype(np.float32), dims=("time", "source", "station", "var"),
								  attrs={"long_name": "Value of each source at the station's pixel"}),
		},
		coords={
			"time": np.array(times, dtype="datetime64[ns]"), "station": list(stations["station"]), "var": list(variables),
			"source": model_names + list(MESONET_RTMA_SOURCES), "model": model_names,
			"lat": ("station", stations["lat"].to_numpy()), "lon": ("station", stations["lon"].to_numpy()),
			"pixel_y": ("station", stations["y"].to_numpy()), "pixel_x": ("station", stations["x"].to_numpy()),
			"pixel_dist_km": ("station", stations["dist_km"].to_numpy()),
		},
		attrs={
			"start_time": times[0].strftime(TIME_FORMAT), "end_time": times[-1].strftime(TIME_FORMAT),
			"definition": "RTMA ges = output - output_residual; RTMA anl = rtma_anl; report = latest within "
						  f"{MESONET_MAX_AGE_MIN} min before the hour; stations snapped to the nearest pixel within "
						  f"{MESONET_MAX_DIST_KM} km",
		},
	)


def get_or_compute_mesonet_pairs(model_dirs, times, stations, output_dir, overwrite=False, **kwargs):
	"""Load mesonet_pairs_[start]_[end].nc if it matches the requested models, times, stations and variables, else compute."""
	out_path = os.path.join(output_dir, stats_filename("mesonet_pairs", times[0], times[-1]))
	model_names = [os.path.basename(os.path.normpath(d)) for d in model_dirs]
	variables = list(kwargs.get("variables", VARIABLES))
	if os.path.exists(out_path) and not overwrite:
		cached = xr.load_dataset(out_path)
		if (np.array_equal(cached.time.values, np.array(times, dtype="datetime64[ns]"))
				and list(cached.model.values) == model_names
				and list(cached.station.values) == list(stations["station"])
				and all(var in cached["var"].values for var in variables)):
			print(f"Loading cached Mesonet pairs: {out_path}")
			return cached.sel(var=variables)
	print(f"Computing Mesonet pairs for {len(model_dirs)} models ({len(times)} times, {len(stations)} stations)")
	ds = compute_mesonet_pairs(model_dirs, times, stations, **kwargs)
	save_stats(ds, out_path)
	print(f"Saved {out_path}")
	return ds


def mesonet_qc_rejections(ds, thresholds=MESONET_QC_THRESHOLDS):
	"""Boolean (time, station, var) array: the report of that variable differs from the RTMA analysis at the station pixel
	by more than thresholds[var] (False where there is no report)."""
	obs = ds["obs"].values.astype(np.float64)
	anl = ds["value"].sel(source="RTMA anl").values.astype(np.float64)  # (time, station, var)
	limit = np.array([thresholds[str(v)] for v in ds["var"].values])
	with np.errstate(invalid="ignore"):
		return np.abs(obs - anl) > limit


def mesonet_qc_summary(ds, thresholds=MESONET_QC_THRESHOLDS):
	"""Per station: number of reports and of QC rejections for every variable, most rejections first."""
	import pandas as pd

	rejected = mesonet_qc_rejections(ds, thresholds)
	has_report = np.isfinite(ds["obs"].values)
	table = {"station": [str(s) for s in ds["station"].values]}
	for v, var in enumerate(str(v) for v in ds["var"].values):
		table[f"n_{var}"] = has_report[:, :, v].sum(axis=0)
		table[f"rejected_{var}"] = rejected[:, :, v].sum(axis=0)
	out = pd.DataFrame(table)
	out["rejected_total"] = out[[c for c in out.columns if c.startswith("rejected_")]].sum(axis=1)
	return out.sort_values("rejected_total", ascending=False).reset_index(drop=True)


def _mesonet_scored_pairs(ds, qc_thresholds):
	"""(obs, values, valid, n_candidates, n_rejected) shared by the Mesonet error statistics and plots.

	obs (time, station, var) with the QC-rejected reports set to NaN, values (time, source, station, var), valid (time,
	station, var): the obs and ALL sources are finite, so all sources are scored on the same samples."""
	obs, values = ds["obs"].values.astype(np.float64), ds["value"].values.astype(np.float64)
	n_candidates = np.isfinite(obs).sum(axis=(0, 1))
	n_rejected = np.zeros(obs.shape[2], dtype=np.int64)
	if qc_thresholds is not None:
		rejected = mesonet_qc_rejections(ds, qc_thresholds)
		n_rejected = rejected.sum(axis=(0, 1))
		obs = np.where(rejected, np.nan, obs)
	valid = np.isfinite(obs) & np.isfinite(values).all(axis=1)
	return obs, values, valid, n_candidates, n_rejected


def mesonet_error_stats(ds, qc_thresholds=MESONET_QC_THRESHOLDS):
	"""Bias and RMSE of every source against the Mesonet obs, pooled over all station-hours with a report.

	With qc_thresholds (default MESONET_QC_THRESHOLDS; None disables) each report is first dropped, per variable, if it
	differs from the RTMA analysis by more than the threshold. Each variable uses the station-hours where the obs and ALL
	sources are finite, so all sources are scored on the same samples. Returns {"bias": (source, var), "rmse": (source, var),
	"n": (var,), "n_candidates": (var,) reports before QC, "n_rejected": (var,), "sources": [...], "vars": [...]}.
	"""
	obs, values, valid, n_candidates, n_rejected = _mesonet_scored_pairs(ds, qc_thresholds)
	n_s, n_v = values.shape[1], obs.shape[2]
	bias, rmse, count = np.full((n_s, n_v), np.nan), np.full((n_s, n_v), np.nan), np.zeros(n_v, dtype=np.int64)
	for v in range(n_v):
		count[v] = valid[:, :, v].sum()
		if count[v]:
			err = (values[:, :, :, v] - obs[:, None, :, v]).transpose(1, 0, 2)[:, valid[:, :, v]]  # (source, n)
			bias[:, v] = err.mean(axis=1)
			rmse[:, v] = np.sqrt(np.mean(err ** 2, axis=1))
	return {"bias": bias, "rmse": rmse, "n": count, "n_candidates": n_candidates, "n_rejected": n_rejected,
			"sources": [str(s) for s in ds["source"].values], "vars": [str(v) for v in ds["var"].values]}


def mesonet_hourly_rmse(ds, qc_thresholds=MESONET_QC_THRESHOLDS):
	"""Per-hour RMSE of every source against the Mesonet obs, over the stations scored at that hour (same QC and samples as
	mesonet_error_stats). Returns {"rmse": (time, source, var) with NaN for hours without a scored station, "n": (time, var)
	stations scored, "n_candidates": (var,), "n_rejected": (var,), "times", "sources", "vars"}."""
	obs, values, valid, n_candidates, n_rejected = _mesonet_scored_pairs(ds, qc_thresholds)
	n_t, n_s, n_v = obs.shape[0], values.shape[1], obs.shape[2]
	count = valid.sum(axis=1)  # (time, var)
	rmse = np.full((n_t, n_s, n_v), np.nan)
	for v in range(n_v):
		sq = np.where(valid[:, None, :, v], np.square(values[:, :, :, v] - obs[:, None, :, v]), 0.0)  # (time, source, station)
		has = count[:, v] > 0
		rmse[has, :, v] = np.sqrt(sq[has].sum(axis=2) / count[has, v][:, None])
	return {"rmse": rmse, "n": count, "n_candidates": n_candidates, "n_rejected": n_rejected, "times": ds["time"].values,
			"sources": [str(s) for s in ds["source"].values], "vars": [str(v) for v in ds["var"].values]}


def plot_mesonet_rmse_boxplots(ds, variables, output_dir, qc_thresholds=MESONET_QC_THRESHOLDS):
	"""bar_chart_rmse_boxplot_[start]_[end]_<var>.png in output_dir/bar_charts, one per variable: box-and-whisker plots of the
	RMSE vs the Oklahoma Mesonet obs with a box per source (each requested model, RTMA ges, RTMA anl), same QC and samples as
	plot_mesonet_bar_charts. A box is the distribution of the hourly RMSE (one value per hour, over that hour's scored
	stations; hours without any are left out), so no bootstrap: box 25-75 %, whiskers 2.5-97.5 % of the hourly values,
	diamond = their mean. Colours as in plot_mesonet_bar_charts."""
	stats = mesonet_hourly_rmse(ds, qc_thresholds)
	sources = stats["sources"]
	n_models = len(sources) - len(MESONET_RTMA_SOURCES)
	colors = [CORR_PALETTE[i % len(CORR_PALETTE)] for i in range(n_models)] + [CORR_REF_COLORS["ges"], CORR_REF_COLORS["anl"]]
	tag = f"{ds.attrs['start_time']}_{ds.attrs['end_time']}"
	out_dir = plot_subdir(output_dir, BAR_CHART_DIR)
	saved = []
	for var in variables:
		v = stats["vars"].index(var)
		scale, units = _plot_scale(var)
		has = stats["n"][:, v] > 0
		qc_note = (f" QC: {stats['n_rejected'][v]:,} of {stats['n_candidates'][v]:,} reports rejected (|obs - RTMA anl| > "
				   f"{qc_thresholds[var] * scale:g} {units})." if qc_thresholds is not None else "")
		footnote = (f"RMSE vs the Oklahoma Mesonet obs at the station pixels, one value per hour ({int(has.sum()):,} hours, "
					f"mean {stats['n'][has, v].mean():.0f} stations/hour, min {int(stats['n'][has, v].min())}). "
					f"Box: 25-75 %, whiskers: 2.5-97.5 % of the hourly values; diamond: their mean. No bootstrap.{qc_note}")
		series = []
		for s, name in enumerate(sources):
			values = stats["rmse"][has, s, v] * scale
			series.append((model_label(sources[s]), values, float(values.mean()), colors[s]))
		path = os.path.join(out_dir, f"bar_chart_rmse_boxplot_{tag}_{var}.png")
		_plot_corr_boxes(series, f"$\\mathbf{{{var}}}$ (RMSE vs Oklahoma Mesonet obs)", path, footnote,
						 ylabel=f"RMSE [{units}]", value_label="mean RMSE")
		saved.append(path)
	return saved


def plot_mesonet_bar_charts(ds, variables, output_dir, qc_thresholds=MESONET_QC_THRESHOLDS):
	"""bar_chart_bias_rmse_[start]_[end]_<var>.png in output_dir/bar_charts, one per variable: a bias panel and an RMSE
	panel with one bar per source (each requested model, RTMA ges, RTMA anl), scored against the Oklahoma Mesonet obs
	(see mesonet_error_stats, including the |obs - RTMA anl| QC). The legend lists every source with its bias and RMSE."""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	from matplotlib.patches import Patch

	stats = mesonet_error_stats(ds, qc_thresholds)
	sources = stats["sources"]
	n_models = len(sources) - len(MESONET_RTMA_SOURCES)
	colors = [CORR_PALETTE[i % len(CORR_PALETTE)] for i in range(n_models)] + [CORR_REF_COLORS["ges"], CORR_REF_COLORS["anl"]]
	tag = f"{ds.attrs['start_time']}_{ds.attrs['end_time']}"
	print("\nMesonet comparison:")
	saved = []
	for var in variables:
		v = stats["vars"].index(var)
		scale, units = _plot_scale(var)
		bias, rmse = stats["bias"][:, v] * scale, stats["rmse"][:, v] * scale
		entries = [f"{model_label(name)} (bias {b:.3g}, RMSE {r:.3g})" for name, b, r in zip(sources, bias, rmse)]
		# two legend columns at 8 pt: ~0.07 in per character plus ~0.5 in per column for the handle and spacing
		fig_w = min(20.0, max(8.0, 2 * (0.07 * max(len(e) for e in entries) + 0.5) + 1.0))
		fig, axes = plt.subplots(1, 2, figsize=(fig_w, 4.8))
		for ax, (label, values) in zip(axes, (("Bias", bias), ("RMSE", rmse))):
			bars = ax.bar(range(len(sources)), values, color=colors, edgecolor="k", linewidth=0.5)
			ax.bar_label(bars, fmt="%.3g", fontsize=7, padding=2)
			if label == "Bias":
				ax.axhline(0, color="k", lw=0.8)
			ax.margins(y=0.15)
			ax.set_xticks([])
			ax.set_title(label, fontsize=10)
			ax.set_ylabel(f"{label} [{units}]")
			ax.grid(axis="y", alpha=0.3)
		qc_note = (f"\nQC: {stats['n_rejected'][v]:,} of {stats['n_candidates'][v]:,} reports rejected (|obs - RTMA anl| > "
				   f"{qc_thresholds[var] * scale:g} {units})" if qc_thresholds is not None else "")
		fig.suptitle(f"{var}: bias and RMSE vs Oklahoma Mesonet obs at the station pixels\n"
					 f"{ds.attrs['start_time']} to {ds.attrs['end_time']} (n={stats['n'][v]:,} station-hours){qc_note}", fontsize=11)
		fig.legend(handles=[Patch(facecolor=c, edgecolor="k", label=e) for c, e in zip(colors, entries)], loc="lower center",
				   ncol=min(len(sources), 2), fontsize=8, frameon=False)
		fig.tight_layout(rect=(0, 0.06 * -(-len(sources) // 2), 1, 1))
		path = os.path.join(plot_subdir(output_dir, BAR_CHART_DIR), f"bar_chart_bias_rmse_{tag}_{var}.png")
		fig.savefig(path, dpi=150)
		plt.close(fig)
		saved.append(path)
		print(f"  {var} (n={stats['n'][v]:,}, QC-rejected {stats['n_rejected'][v]:,} of {stats['n_candidates'][v]:,}): " + "; ".join(entries))
	return saved


# ------------------------------------------------------------------------------------------------------------------
# Oklahoma Mesonet reports as MODEL INPUT (inference with the Mesonet stations added; no new dataset files). A small table of
# the Mesonet reports of every hour, with the RTMA analysis of that hour at the station pixels (for the QC) and whether the
# dataset already has a station there, is built once (compute_mesonet_inputs); utils/inference_functions.MesonetInputs turns
# it into the stations of an analysis hour (QC, all three window hours present) and inserts them into the model input.
# ------------------------------------------------------------------------------------------------------------------
# the dataset builder's reject_out_of_bounds_obs ranges (t degC, q kg/kg, winds m/s); a report outside them is dropped
MESONET_INPUT_RANGES = {"t": (-40.0, 50.0), "q": (0.0, 0.025), "u10": (-25.0, 25.0), "v10": (-25.0, 25.0)}


def _mesonet_hour_reports(hour, ioda_root, names, variables):
	"""(obs (n_stations, n_variables) in degC / kg/kg / m/s, age_min (n_stations)) of the report each station has for the analysis
	hour (the same selection as the Mesonet-vs-model comparison: latest within MESONET_MAX_AGE_MIN before the hour, all four
	quality markers good); NaN where there is none."""
	import pandas as pd

	obs = np.full((len(names), len(variables)), np.nan)
	age = np.full(len(names), np.nan)
	paths = (mesonet_file_path(hour - timedelta(hours=h), ioda_root) for h in (0, 1))
	frames = [load_ok_mesonet_file(path) for path in paths if os.path.exists(path)]
	if frames:
		report = select_report_for_hour(pd.concat(frames, ignore_index=True), hour).set_index("station").reindex(names)
		for v, var in enumerate(variables):
			obs[:, v] = report[var].to_numpy(dtype=np.float64) - (273.15 if var == "t" else 0.0)  # K -> deg C
		age[:] = report["age_min"].to_numpy(dtype=np.float64)
	return obs, age


def _mesonet_inputs_chunk(hours, ioda_root, stations, dataset_dir, stats_path, variables):
	"""(obs, age, anl, real_station, dataset_file) of a chunk of hours; see compute_mesonet_inputs."""
	import pandas as pd

	stats = pd.read_csv(stats_path).set_index("variable")
	n_t, n_s, n_v = len(hours), len(stations), len(variables)
	obs = np.full((n_t, n_s, n_v), np.nan)
	age = np.full((n_t, n_s), np.nan)
	anl = np.full((n_t, n_s, n_v), np.nan)
	real = np.zeros((n_t, n_s), dtype=np.int8)
	has_file = np.zeros(n_t, dtype=np.int8)
	y, x = stations["y"].to_numpy(), stations["x"].to_numpy()
	y0, y1, x0, x1 = y.min(), y.max() + 1, x.min(), x.max() + 1  # only this window of each dataset file is read
	ly, lx = y - y0, x - x0
	names = list(stations["station"])
	for t_idx, hour in enumerate(hours):
		obs[t_idx], age[t_idx] = _mesonet_hour_reports(hour, ioda_root, names, variables)
		path = os.path.join(dataset_dir, f"{hour:%Y-%m-%d_%H}.nc")
		if not os.path.exists(path):
			continue  # no analysis for this hour: the report cannot be quality controlled
		has_file[t_idx] = 1
		with h5py.File(path, "r") as h5:
			real[t_idx] = h5["obs_mask"][y0:y1, x0:x1][ly, lx] != 0
			for v, var in enumerate(variables):
				norm = h5[f"rtma_anl_{var}"][y0:y1, x0:x1][ly, lx].astype(np.float64)
				lo, hi = float(stats.loc[f"rtma_anl_{var}", "min"]), float(stats.loc[f"rtma_anl_{var}", "max"])
				anl[t_idx, :, v] = (norm + 1.0) * (hi - lo) / 2.0 + lo
	return obs, age, anl, real, has_file


def compute_mesonet_inputs(hours, stations, dataset_dir, stats_path, variables=VARIABLES, ioda_root=MESONET_IODA_ROOT, num_workers=1):
	"""Table of the Mesonet reports of every hour in hours (consecutive hours, oldest first) at the station pixels.

	stations = DataFrame from mesonet_station_pixels. Variables: obs (the report of that hour; degC / kg/kg / m/s; NaN = none),
	obs_age_min, anl (RTMA analysis of that hour at the station pixel, from the dataset file of that hour; NaN if the hour has no
	dataset file), real_station (the dataset has a station at that pixel at that hour: obs_mask) and dataset_file (per hour).
	"""
	variables = tuple(variables)
	times_per_task = max(1, -(-len(hours) // (4 * max(num_workers, 1))))
	chunks = [hours[i:i + times_per_task] for i in range(0, len(hours), times_per_task)]
	args = [(chunk, ioda_root, stations, dataset_dir, stats_path, variables) for chunk in chunks]
	parts = []
	if num_workers > 1:
		with ProcessPoolExecutor(num_workers, mp_context=mp.get_context("spawn")) as pool:
			for done, result in enumerate(pool.map(_mesonet_inputs_chunk, *zip(*args)), 1):
				parts.append(result)
				print(f"  Mesonet inputs: {min(done * times_per_task, len(hours))}/{len(hours)} hours", flush=True)
	else:
		for done, arg in enumerate(args, 1):
			parts.append(_mesonet_inputs_chunk(*arg))
			print(f"  Mesonet inputs: {min(done * times_per_task, len(hours))}/{len(hours)} hours", flush=True)
	obs, age, anl, real, has_file = (np.concatenate([p[i] for p in parts], axis=0) for i in range(5))
	return xr.Dataset(
		{
			"obs": xr.DataArray(obs.astype(np.float32), dims=("time", "station", "var"),
								attrs={"long_name": "Oklahoma Mesonet report of the hour (t in degC, q in kg/kg, winds in m/s)"}),
			"obs_age_min": xr.DataArray(age.astype(np.float32), dims=("time", "station")),
			"anl": xr.DataArray(anl.astype(np.float32), dims=("time", "station", "var"),
								attrs={"long_name": "RTMA analysis of the hour at the station pixel (dataset file of that hour)"}),
			"real_station": xr.DataArray(real, dims=("time", "station"),
										 attrs={"long_name": "The dataset has a station at the pixel at that hour (obs_mask)"}),
			"dataset_file": xr.DataArray(has_file, dims=("time",), attrs={"long_name": "A dataset file exists for the hour"}),
		},
		coords={
			"time": np.array(hours, dtype="datetime64[ns]"), "station": list(stations["station"]), "var": list(variables),
			"lat": ("station", stations["lat"].to_numpy()), "lon": ("station", stations["lon"].to_numpy()),
			"pixel_y": ("station", stations["y"].to_numpy()), "pixel_x": ("station", stations["x"].to_numpy()),
		},
		attrs={
			"start_time": hours[0].strftime(TIME_FORMAT), "end_time": hours[-1].strftime(TIME_FORMAT),
			"dataset_dir": os.path.abspath(dataset_dir),
			"definition": f"report = latest within {MESONET_MAX_AGE_MIN} min before the hour, all four quality markers in "
						  f"{MESONET_GOOD_QM}; stations snapped to the nearest pixel within {MESONET_MAX_DIST_KM} km",
		},
	)


def mesonet_input_usable(ds, thresholds=MESONET_QC_THRESHOLDS, ranges=MESONET_INPUT_RANGES):
	"""(time, station) bool of the reports that may be used as model input, and the counts by reason.

	A report is usable if it has all four variables, the RTMA analysis of its hour is known, EVERY variable is within thresholds[var]
	of that analysis (a station is present in all variables or not at all, so one bad variable rejects the report) and within
	the dataset builder's physical ranges.
	"""
	obs, anl = ds["obs"].values.astype(np.float64), ds["anl"].values.astype(np.float64)
	variables = [str(v) for v in ds["var"].values]
	limit = np.array([thresholds[v] for v in variables])
	low, high = (np.array([ranges[v][i] for v in variables]) for i in (0, 1))
	has_report, has_anl = np.isfinite(obs).all(-1), np.isfinite(anl).all(-1)
	with np.errstate(invalid="ignore"):
		qc_ok = (np.abs(obs - anl) <= limit).all(-1)
		range_ok = ((obs >= low) & (obs <= high)).all(-1)
	usable = has_report & has_anl & qc_ok & range_ok
	counts = {"reports": int(has_report.sum()), "no analysis (no dataset file that hour)": int((has_report & ~has_anl).sum()),
			  "failed |obs - RTMA anl| QC": int((has_report & has_anl & ~qc_ok).sum()),
			  "failed physical range": int((has_report & has_anl & qc_ok & ~range_ok).sum()), "usable": int(usable.sum())}
	return usable, counts


def mesonet_input_complete(usable, window=3):
	"""(time, station) bool: usable at the hour and at the window-1 hours before it (consecutive hours); False for the first
	window-1 hours of the table."""
	complete = usable.copy()
	for lag in range(1, window):
		shifted = np.zeros_like(usable)
		shifted[lag:] = usable[:-lag]
		complete &= shifted
	complete[:window - 1] = False
	return complete


def summarize_mesonet_inputs(ds, out_csv, window=3):
	"""Print and save (per-station csv) what the Mesonet inputs would add over the hours that have a dataset file."""
	import pandas as pd

	usable, counts = mesonet_input_usable(ds)
	complete = mesonet_input_complete(usable, window)
	analysis = ds["dataset_file"].values.astype(bool) & (np.arange(ds.sizes["time"]) >= window - 1)
	real = ds["real_station"].values.astype(bool)
	n_hours = int(analysis.sum())
	per_hour = complete[analysis].sum(axis=1)
	print(f"\nMesonet reports over {ds.sizes['time']} hours ({n_hours} analysis hours with a dataset file), {ds.sizes['station']} stations:")
	for name, n in counts.items():
		print(f"  {name:<42} {n:>9,}")
	print(f"Stations added per analysis hour (usable at all {window} window hours): min {per_hour.min()}, median "
		  f"{int(np.median(per_hour))}, max {per_hour.max()}; hours with none: {int((per_hour == 0).sum())}")
	overlap = complete & real
	print(f"Station-hours added: {int(complete[analysis].sum()):,}; of them {int(overlap[analysis].sum()):,} "
		  f"({100 * overlap[analysis].sum() / max(complete[analysis].sum(), 1):.2f} %) sit on a pixel that already has a station "
		  "at the analysis hour (the Mesonet station replaces it).")
	obs_ok = np.isfinite(ds["obs"].values).all(-1)
	table = pd.DataFrame({
		"station": ds["station"].values, "pixel_y": ds["pixel_y"].values, "pixel_x": ds["pixel_x"].values,
		"hours_with_report": (obs_ok & analysis[:, None]).sum(axis=0), "hours_usable": (usable & analysis[:, None]).sum(axis=0),
		"hours_complete": complete[analysis].sum(axis=0), "hours_on_existing_station": overlap[analysis].sum(axis=0),
	})
	table.to_csv(out_csv, index=False)
	worst = table.sort_values("hours_complete").head(5)
	print("Stations added least often: " + ", ".join(f"{r.station} ({r.hours_complete} h)" for r in worst.itertuples()))
	print(f"Saved {out_csv}")


def get_or_compute_mesonet_inputs(hours, stations, dataset_dir, stats_path, output_dir, overwrite=False, **kwargs):
	"""Load mesonet_inputs_[start]_[end].nc if it matches the requested hours and stations, else compute it."""
	out_path = os.path.join(output_dir, stats_filename("mesonet_inputs", hours[0], hours[-1]))
	if os.path.exists(out_path) and not overwrite:
		cached = xr.load_dataset(out_path)
		if (np.array_equal(cached.time.values, np.array(hours, dtype="datetime64[ns]"))
				and list(cached.station.values) == list(stations["station"])):
			print(f"Loading cached Mesonet inputs: {out_path}")
			return out_path, cached
	print(f"Computing Mesonet inputs for {len(hours)} hours, {len(stations)} stations")
	ds = compute_mesonet_inputs(hours, stations, dataset_dir, stats_path, **kwargs)
	save_stats(ds, out_path)
	print(f"Saved {out_path}")
	return out_path, ds


# ==================================================================================================================
# ARCHIVED (2026-11-02), commented out: held-out RMSE bar charts, 3 or 4 bars per variable, in the style of an older
# ML-RTMA / HRRR / RTMA figure. Bars (left to right): RTMA ges (first guess), RTMA anl (analysis), Model (held-out
# stations) = a *_hold_out_obs inference run, and (4-bar version only) Model (with stations) = the same model run
# without holdout, scored at the same station-hours. All are scored against the station obs at the stations held out
# at each hour. The first guess is recovered as output - output_residual (the inference files do not store it).
#
# To reuse: uncomment the "functions" part below, and copy the commented "driver" part at the end of this block into
# a script (e.g. temp_heldout_bar_chart.py in ADAF_RTMA, importing from utils.stats_functions as shown there). The
# driver is heavy (reads every hourly file), so run it on a compute node from ADAF_RTMA with ADAF_environment active:
#
#	# 4 bars (reads the held-out run and the same run without holdout, here the name minus _hold_out_obs)
#	python temp_heldout_bar_chart.py \
#		--model lowres_EXP_22743744_resume_23412634_hold_out_obs \
#		--num_workers 16
#	# 3 bars (RTMA ges, RTMA anl, Model (held-out stations)); reuses the cached results of the 4-bar run
#	python temp_heldout_bar_chart.py --model lowres_EXP_22743744_resume_23412634_hold_out_obs --three_bars
#
# Output in stats_results/: temp_heldout_rmse_sums_<model>_<start>_<end>.npz (cached pooled results) and
# temp_heldout_rmse_bars_<model>_<start>_<end>[_3bars].png.
# ==================================================================================================================
# --- functions -------------------------------------------------------------------------------------------------
# # "output" = model run with the stations held out (*_hold_out_obs); "output_all" = the same model run without holdout,
# # scored at the same station-hours
# TEMP_KINDS = ("output", "ges", "anl", "output_all")
# # left-to-right bar and legend order in the plot (the cached results keep the TEMP_KINDS column order)
# TEMP_PLOT_ORDER = ("ges", "anl", "output", "output_all")
# # legend labels set by the user; panel titles and figure title are kept from the original figure
# TEMP_LABELS = {"output": "Model (held-out stations)", "ges": "RTMA ges", "anl": "RTMA anl",
# 			   "output_all": "Model (with stations)"}
# TEMP_COLORS = {"output": "#2a7bd9", "ges": "#1cb37c", "anl": "#e0a030", "output_all": "#8e4fc9"}
# # panel title = bold variable name followed by its units in regular weight and parentheses
# TEMP_PANEL_TITLES = {"t": ("t", "\u00b0C"), "q": ("q", "g/kg"), "u10": ("u10", "m/s"), "v10": ("v10", "m/s")}
# TEMP_FIGURE_TITLE = "RMSE vs held-out METAR observations"


# def _temp_sums_chunk(times, model_dir, all_dir, variables):
# 	"""Sum of squared error per (variable, kind in TEMP_KINDS) and sample count per variable, over the stations
# 	held out at each hour (last obs_time_window entry of held_out_obs in model_dir). all_dir is the same model
# 	run without holdout, read at the same hours and pixels; with all_dir=None the "output_all" column is left out."""
# 	import contextlib
#
# 	n_kinds = len(TEMP_KINDS) if all_dir else len(TEMP_KINDS) - 1
# 	sums = np.zeros((len(variables), n_kinds))
# 	counts = np.zeros(len(variables))
# 	for file_time in times:
# 		path = model_file_path(model_dir, file_time)
# 		path_all = model_file_path(all_dir, file_time) if all_dir else None
# 		with h5py.File(path, "r") as h5, (h5py.File(path_all, "r") if all_dir else contextlib.nullcontext()) as h5_all:
# 			if "held_out_obs" not in h5:
# 				raise KeyError(f"{path} is missing held_out_obs; use a *{HOLDOUT_SUFFIX} model directory.")
# 			idx = np.flatnonzero(h5["held_out_obs"][-1].astype(bool).ravel())
# 			if idx.size == 0:
# 				continue
# 			for v_idx, var in enumerate(variables):
# 				sources = [(path, h5, (f"obs_{var}", f"output_{var}", f"output_residual_{var}", f"rtma_anl_{var}"))]
# 				if all_dir:
# 					sources.append((path_all, h5_all, (f"obs_{var}", f"output_{var}")))
# 				for source, handle, names in sources:
# 					for name in names:
# 						if name not in handle:
# 							raise KeyError(f"{source} is missing {name}.")
# 				obs = h5[f"obs_{var}"][-1].ravel()[idx].astype(np.float64)
# 				output = h5[f"output_{var}"][...].ravel()[idx].astype(np.float64)
# 				# output_residual = output - RTMA first guess, so the first guess is recovered by subtraction
# 				ges = output - h5[f"output_residual_{var}"][...].ravel()[idx].astype(np.float64)
# 				anl = h5[f"rtma_anl_{var}"][...].ravel()[idx].astype(np.float64)
# 				fields = (output, ges, anl)
# 				if all_dir:
# 					obs_all = h5_all[f"obs_{var}"][-1].ravel()[idx].astype(np.float64)
# 					if not np.array_equal(obs, obs_all):
# 						raise ValueError(f"{path} and {path_all} have different obs_{var} at the held-out stations; "
# 										 "were the two models run on different input files?")
# 					fields += (h5_all[f"output_{var}"][...].ravel()[idx].astype(np.float64),)
# 				if not (np.isfinite(obs).all() and all(np.isfinite(f).all() for f in fields)):
# 					raise ValueError(f"{path}: non-finite obs or field value at held-out stations for {var}.")
# 				for k_idx, field in enumerate(fields):
# 					sums[v_idx, k_idx] += np.sum(np.square(field - obs))
# 				counts[v_idx] += idx.size
# 	return sums, counts


# def temp_heldout_rmse_by_field(model_dir, all_dir, times, variables=VARIABLES, num_workers=1):
# 	"""Pooled RMSE vs station obs at held-out stations for the held-out-stations model run, the RTMA first guess,
# 	the RTMA analysis and (if all_dir is given) the same model run with all stations.
#
# 	Returns (rmse (n_variables, 4 or, with all_dir=None, 3 columns: the first columns of TEMP_KINDS), n (station-hours
# 	per variable)). Every held-out station-hour counts equally (unlike the hourly-RMSE time series, which weights
# 	each hour equally). Units are those of the files (q in kg/kg).
# 	"""
# 	times_per_task = max(1, -(-len(times) // (4 * max(num_workers, 1))))
# 	chunks = [times[i:i + times_per_task] for i in range(0, len(times), times_per_task)]
# 	args = [(chunk, model_dir, all_dir, tuple(variables)) for chunk in chunks]
# 	parts = []
# 	if num_workers > 1:
# 		with ProcessPoolExecutor(num_workers, mp_context=mp.get_context("spawn")) as pool:
# 			for done, result in enumerate(pool.map(_temp_sums_chunk, *zip(*args)), 1):
# 				parts.append(result)
# 				print(f"  held-out RMSE: {min(done * times_per_task, len(times))}/{len(times)} times", flush=True)
# 	else:
# 		for done, arg in enumerate(args, 1):
# 			parts.append(_temp_sums_chunk(*arg))
# 			print(f"  held-out RMSE: {min(done * times_per_task, len(times))}/{len(times)} times", flush=True)
# 	sums = sum(part[0] for part in parts)
# 	counts = sum(part[1] for part in parts)
# 	if (counts == 0).any():
# 		raise ValueError("No held-out station observations found for some variable.")
# 	return np.sqrt(sums / counts[:, None]), counts


# def temp_plot_heldout_bars(rmse, variables, out_path):
# 	"""One row of bar panels (one per variable, one bar per field), styled after the original figure.
#
# 	rmse is the (n_variables, 3 or 4) array from temp_heldout_rmse_by_field, whose columns are the first entries of
# 	TEMP_KINDS; with three columns the "Model (with stations)" bar is left out. q is shown in g/kg. Each panel is
# 	scaled on its own, as in the original.
# 	"""
# 	import matplotlib
# 	matplotlib.use("Agg")
# 	import matplotlib.pyplot as plt
# 	from matplotlib.patches import Patch
#
# 	available = TEMP_KINDS[:rmse.shape[1]]
# 	plot_order = [kind for kind in TEMP_PLOT_ORDER if kind in available]
# 	column = [available.index(kind) for kind in plot_order]
# 	fig, axes = plt.subplots(1, len(variables), figsize=(12.5 if len(plot_order) > 3 else 10.8, 3.9), squeeze=False)
# 	for ax, var, values in zip(axes[0], variables, rmse):
# 		values = values[column] * _plot_scale(var)[0]
# 		bars = ax.bar(range(len(plot_order)), values, width=0.66, color=[TEMP_COLORS[k] for k in plot_order])
# 		for bar, value in zip(bars, values):
# 			ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02 * values.max(), f"{value:.2f}",
# 					ha="center", va="bottom", fontsize=10.5, fontweight="bold")
# 		ax.set_xlim(-0.6, len(plot_order) - 0.4)
# 		ax.set_ylim(0, values.max() * 1.25)
# 		name, unit = TEMP_PANEL_TITLES.get(var, (var, _plot_scale(var)[1]))
# 		# mathtext bold (same DejaVu Sans family) for the name only; the units stay regular weight
# 		ax.set_title(f"$\\mathbf{{{name}}}$ ({unit})", fontsize=17, pad=22)
# 		ax.set_xticks([])
# 		ax.set_yticks([])
# 		for side in ("top", "right", "left"):
# 			ax.spines[side].set_visible(False)
# 		ax.spines["bottom"].set_color("#bbbbbb")
# 	fig.suptitle(TEMP_FIGURE_TITLE, fontsize=13, y=0.98)
# 	fig.legend(handles=[Patch(color=TEMP_COLORS[k], label=TEMP_LABELS[k]) for k in plot_order], loc="lower center",
# 			   ncol=len(plot_order), frameon=False, fontsize=12, handlelength=1.6, columnspacing=1.8)
# 	fig.tight_layout(rect=(0, 0.1, 1, 0.93))
# 	os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
# 	fig.savefig(out_path, dpi=150)
# 	plt.close(fig)
# 	return out_path
#
# --- driver (copy into temp_heldout_bar_chart.py in ADAF_RTMA to run) -------------------------------------------
# import argparse
# import os
# from pathlib import Path
#
# import numpy as np
#
# from utils.stats_functions import (
# 	DEFAULT_DATA_ROOT,
# 	HOLDOUT_SUFFIX,
# 	TEMP_KINDS,
# 	VARIABLES,
# 	list_model_files,
# 	parse_hour,
# 	temp_heldout_rmse_by_field,
# 	temp_plot_heldout_bars,
# )
#
#
# def get_args():
# 	parser = argparse.ArgumentParser(description="Held-out RMSE bar chart (3 or 4 bars); see the comment above the functions.")
# 	parser.add_argument("--model", required=True, help="A *_hold_out_obs model subfolder under --data_root.")
# 	parser.add_argument("--three_bars", action="store_true",
# 						help="Draw only RTMA ges, RTMA anl and Model (held-out stations); the run with all stations "
# 							 "is not read.")
# 	parser.add_argument("--all_stations_model", default=None,
# 						help=f"The same model run without holdout (default: --model without the {HOLDOUT_SUFFIX} "
# 							 "suffix); unused with --three_bars.")
# 	parser.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
# 	parser.add_argument("--output_dir", default=str(Path(__file__).parent / "stats_results"))
# 	parser.add_argument("--variables", nargs="+", default=list(VARIABLES), choices=VARIABLES)
# 	parser.add_argument("--start_time", type=parse_hour, default=None, help="Inclusive, YYYY-MM-DD_HH.")
# 	parser.add_argument("--end_time", type=parse_hour, default=None, help="Inclusive, YYYY-MM-DD_HH.")
# 	parser.add_argument("--num_workers", type=int, default=1)
# 	parser.add_argument("--overwrite", action="store_true", help="Recompute even if the cached results exist.")
# 	args = parser.parse_args()
# 	if args.three_bars:
# 		args.all_stations_model = ""
# 	elif args.all_stations_model is None:
# 		if not args.model.endswith(HOLDOUT_SUFFIX):
# 			parser.error(f"--model does not end with {HOLDOUT_SUFFIX}; give --all_stations_model explicitly.")
# 		args.all_stations_model = args.model[:-len(HOLDOUT_SUFFIX)]
# 	return args
#
#
# def main():
# 	args = get_args()
# 	model_dir = os.path.join(args.data_root, args.model)
# 	all_dir = os.path.join(args.data_root, args.all_stations_model) if args.all_stations_model else None
# 	times_held = {entry[0] for entry in list_model_files(model_dir, args.start_time, args.end_time)}
# 	if all_dir:
# 		times_all = {entry[0] for entry in list_model_files(all_dir, args.start_time, args.end_time)}
# 		times = sorted(times_held & times_all)
# 		if not times:
# 			raise FileNotFoundError(f"No common hourly files in {model_dir} and {all_dir} for the requested period.")
# 		if len(times) != len(times_held) or len(times) != len(times_all):
# 			print(f"NOTE: using the {len(times)} hours present in both runs "
# 				  f"({len(times_held)} in {args.model}, {len(times_all)} in {args.all_stations_model}).")
# 	else:
# 		times = sorted(times_held)
# 		if not times:
# 			raise FileNotFoundError(f"No hourly files in {model_dir} for the requested period.")
# 	tag = f"{times[0]:%Y-%m-%d_%H}_{times[-1]:%Y-%m-%d_%H}"
# 	cache = os.path.join(args.output_dir, f"temp_heldout_rmse_sums_{args.model}_{tag}.npz")
# 	variables = list(args.variables)
# 	kinds = list(TEMP_KINDS[:3] if args.three_bars else TEMP_KINDS)
#
# 	rmse = counts = None
# 	if os.path.exists(cache) and not args.overwrite:
# 		saved = np.load(cache)
# 		# a four-bar cache also serves --three_bars (its first three columns are the same quantities)
# 		if (list(saved["variables"]) == variables and list(saved["kinds"])[:len(kinds)] == kinds
# 				and (args.three_bars or str(saved["all_stations_model"]) == args.all_stations_model)
# 				and int(saved["n_times"]) == len(times)):
# 			rmse, counts = saved["rmse"][:, :len(kinds)], saved["n"]
# 			print(f"Using cached results from {cache}")
# 		else:
# 			print(f"Cached results in {cache} do not match this request; recomputing.")
# 	if rmse is None:
# 		print(f"{len(times)} hourly files, {times[0]:%Y-%m-%d_%H} to {times[-1]:%Y-%m-%d_%H}; "
# 			  f"all-stations run: {args.all_stations_model or 'not used'}")
# 		rmse, counts = temp_heldout_rmse_by_field(model_dir, all_dir, times, variables, args.num_workers)
# 		os.makedirs(args.output_dir, exist_ok=True)
# 		np.savez(cache, rmse=rmse, n=counts, variables=np.array(variables), kinds=np.array(kinds),
# 				 all_stations_model=args.all_stations_model, n_times=len(times))
# 		print(f"Saved {cache}")
#
# 	print(f"\nRMSE vs held-out station obs, {args.model}, {tag} (file units; q in kg/kg):")
# 	print(f"{'var':>5} {'n':>10} " + " ".join(f"{kind:>12}" for kind in kinds))
# 	for var, n, row in zip(variables, counts, rmse):
# 		print(f"{var:>5} {int(n):>10} " + " ".join(f"{value:>12.5g}" for value in row))
# 	suffix = "_3bars" if args.three_bars else ""
# 	out_path = os.path.join(args.output_dir, f"temp_heldout_rmse_bars_{args.model}_{tag}{suffix}.png")
# 	print(f"Saved {temp_plot_heldout_bars(rmse, variables, out_path)}")
#
#
# if __name__ == "__main__":
# 	main()
# ==================================================================================================================
