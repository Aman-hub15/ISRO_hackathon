"""
hcho_process.py - HCHO composites, climatology and the anomaly field.

PHASE 8, Objective 2. There is NO ground truth for HCHO over India, so this
pipeline cannot be validated against observations. Its credibility rests
entirely on method transparency and internal consistency.

THE STEP MOST PEOPLE SKIP, AND THE ONE THAT SAVES THE PROJECT
-------------------------------------------------------------
Comparing RAW HCHO to fire counts gives you a correlation driven by shared
seasonality. HCHO over India has four sources:

    1. biogenic isoprene oxidation   (temperature-driven, peaks warm season)
    2. biomass burning                (peaks Oct-Nov in the northwest)
    3. anthropogenic VOCs             (roughly aseasonal, urban)
    4. background methane oxidation   (near-constant floor)

Fires and biogenic emissions BOTH peak in warm, dry periods. So a raw
correlation between fire counts and HCHO is inflated by a confounder that has
nothing to do with burning. Working in ANOMALIES - HCHO minus its own
per-cell seasonal baseline - removes the shared seasonal cycle and is the
minimum defensible treatment. Partial correlation controlling for temperature
(fire_hcho_stats.py) is the next layer.

WHY COMPOSITES ARE MANDATORY HERE
---------------------------------
A single-day TROPOMI HCHO pixel has a signal comparable to its retrieval
noise over most of India. Negative values are LEGITIMATE and must not be
clipped: clipping biases every subsequent average upward. Compositing over
8 days to a month is what lifts the signal above the noise, and it is why
Objective 2 operates on composites while Objective 1 needs daily values.

Input  : gridded HCHO GeoTIFF/NetCDF from gee/01_hcho_monthly.js, or
         point CSVs from s5p_reader.py
Output : data/intermediate/hcho_composites.nc
         data/intermediate/hcho_anomalies.nc

Usage
-----
    python -m src.hcho_hotspots.hcho_process \
        --input-dir data/intermediate/gee_grids \
        --out-dir data/intermediate --freq monthly
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

LOGGER = logging.getLogger(__name__)

# Filters applied BEYOND the qa_value threshold, following published India
# HCHO studies. GEE L3 has already applied qa >= 0.50; these are additional.
MAX_CLOUD_FRACTION = 0.30
MAX_SOLAR_ZENITH = 70.0

# Minimum observations before a composite cell is trusted. Below this the
# mean is dominated by retrieval noise rather than atmospheric signal.
MIN_OBS_DAILY = 1
MIN_OBS_WEEKLY = 3
MIN_OBS_MONTHLY = 8
MIN_OBS_SEASONAL = 20


def load_hcho_grids(input_dir: str | Path,
                    pattern: str = "hcho*") -> xr.Dataset:
    """
    Load gridded HCHO exports into one time-indexed Dataset.

    Expects files named with a parseable date, e.g. hcho_monthly_2023_10.tif
    or hcho_20231105.nc, each carrying an hcho_mean band and ideally an
    obs_count band.
    """
    input_dir = Path(input_dir)
    files = sorted(list(input_dir.glob(f"{pattern}.tif"))
                   + list(input_dir.glob(f"{pattern}.nc")))
    if not files:
        raise FileNotFoundError(f"No HCHO grids matching '{pattern}' in {input_dir}")

    LOGGER.info("Loading %d HCHO grid file(s) from %s", len(files), input_dir)
    arrays, counts, times = [], [], []

    for path in files:
        stamp = _parse_date_from_name(path.name)
        if stamp is None:
            LOGGER.warning("Cannot parse a date from %s; skipping.", path.name)
            continue
        try:
            if path.suffix == ".nc":
                ds = xr.open_dataset(path)
                mean = ds["hcho_mean"] if "hcho_mean" in ds else ds[list(ds.data_vars)[0]]
                count = ds["obs_count"] if "obs_count" in ds else xr.full_like(mean, np.nan)
            else:
                import rioxarray
                raster = rioxarray.open_rasterio(path)
                mean = raster.isel(band=0).rename({"y": "latitude", "x": "longitude"})
                count = (raster.isel(band=1).rename({"y": "latitude", "x": "longitude"})
                         if raster.sizes.get("band", 1) > 1
                         else xr.full_like(mean, np.nan))
            arrays.append(mean.drop_vars(
                [v for v in ("band", "spatial_ref") if v in mean.coords]))
            counts.append(count.drop_vars(
                [v for v in ("band", "spatial_ref") if v in count.coords]))
            times.append(stamp)
        except Exception as exc:                        # noqa: BLE001
            LOGGER.error("Could not read %s: %s", path.name, exc)

    if not arrays:
        raise RuntimeError("No HCHO grid could be read.")

    time_index = pd.DatetimeIndex(times)
    ds = xr.Dataset({
        "hcho": xr.concat(arrays, dim=pd.Index(time_index, name="time")),
        "obs_count": xr.concat(counts, dim=pd.Index(time_index, name="time")),
    }).sortby("time")
    ds["hcho"].attrs = {"units": "molec cm-2",
                        "long_name": "HCHO tropospheric column"}
    LOGGER.info("Loaded HCHO: %s", dict(ds.sizes))
    return ds


def _parse_date_from_name(name: str) -> pd.Timestamp | None:
    """Pull a date out of a filename, tolerating several conventions."""
    import re
    for pattern, fmt in [(r"(\d{4})[_-](\d{2})[_-](\d{2})", "ymd"),
                         (r"(\d{8})", "compact"),
                         (r"(\d{4})[_-](\d{2})", "ym")]:
        m = re.search(pattern, name)
        if not m:
            continue
        try:
            if fmt == "ymd":
                return pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
            if fmt == "compact":
                return pd.Timestamp(m.group(1))
            return pd.Timestamp(f"{m.group(1)}-{m.group(2)}-01")
        except Exception:                               # noqa: BLE001
            continue
    return None


def quality_filter_points(df: pd.DataFrame,
                          max_cloud: float = MAX_CLOUD_FRACTION,
                          max_sza: float = MAX_SOLAR_ZENITH) -> pd.DataFrame:
    """
    Additional HCHO filters beyond qa_value, for point data from s5p_reader.

    Published India HCHO work routinely adds cloud fraction < 0.3 and solar
    zenith angle < 70 deg on top of qa_value >= 0.5. Both reduce retrieval
    error; both also remove more data in the monsoon than in winter, which
    is a seasonal sampling bias to state in the limitations.

    NEGATIVES ARE KEPT DELIBERATELY. See the module docstring.
    """
    out = df.copy()
    n0 = len(out)

    if "cloud_fraction" in out.columns:
        out = out[out["cloud_fraction"].fillna(0) < max_cloud]
        LOGGER.info("cloud_fraction < %.2f: %d -> %d", max_cloud, n0, len(out))
    else:
        LOGGER.info("No cloud_fraction column; that filter was not applied.")

    n1 = len(out)
    if "solar_zenith_angle" in out.columns:
        out = out[out["solar_zenith_angle"].fillna(0) < max_sza]
        LOGGER.info("solar_zenith_angle < %.0f deg: %d -> %d", max_sza, n1, len(out))

    n_neg = int((out.get("hcho_molec_cm2", pd.Series(dtype=float)) < 0).sum())
    if n_neg:
        LOGGER.info("Retained %d negative HCHO retrievals (%.1f%%). These are "
                    "legitimate: single-pixel signal is comparable to noise, "
                    "and clipping would bias every composite upward.",
                    n_neg, 100 * n_neg / max(len(out), 1))
    return out


def composite(ds: xr.Dataset, freq: str = "monthly",
              min_obs: int | None = None) -> xr.Dataset:
    """
    Temporal composite with an observation-count layer.

    freq: 'daily' | '8day' | 'weekly' | 'monthly' | 'seasonal'

    The count layer is NOT optional. Every HCHO map must be read alongside
    how many retrievals built it, and cells below min_obs are masked rather
    than shown, because a 'monthly mean' from two orbits is noise.
    """
    rule = {"daily": "1D", "8day": "8D", "weekly": "1W",
            "monthly": "1MS", "seasonal": "QS-DEC"}.get(freq)
    if rule is None:
        raise ValueError(f"Unknown freq '{freq}'. "
                         f"Use daily/8day/weekly/monthly/seasonal.")
    if min_obs is None:
        min_obs = {"daily": MIN_OBS_DAILY, "8day": MIN_OBS_WEEKLY,
                   "weekly": MIN_OBS_WEEKLY, "monthly": MIN_OBS_MONTHLY,
                   "seasonal": MIN_OBS_SEASONAL}[freq]

    # Resample each DataArray. Indexing a Dataset's resample object with
    # ds.resample(...)["hcho"] selects a GROUP, not a variable, and raises
    # KeyError - the variable must be selected before resampling.
    var = "hcho" if "hcho" in ds else "hcho_mean"
    series = ds[var].resample(time=rule)
    out = xr.Dataset({
        "hcho_mean": series.mean(),
        "hcho_std": series.std(),
        "n_obs": series.count(),
    })
    # Carry through the satellite's own per-pixel retrieval count when present.
    if "obs_count" in ds:
        out["retrieval_count"] = ds["obs_count"].resample(time=rule).sum()

    before = int(np.isfinite(out["hcho_mean"]).sum())

    # WHICH COUNT TO THRESHOLD ON.
    # n_obs counts the INPUT PERIODS that went into this composite. If the
    # input is already monthly (which is exactly what gee/01_hcho_monthly.js
    # produces), then resampling monthly gives n_obs = 1 everywhere and a
    # min_obs of 8 would mask EVERY CELL - silently blanking every map.
    # The physically meaningful count is the satellite's own retrieval count,
    # so prefer retrieval_count whenever it is available.
    if "retrieval_count" in out:
        count_var, count_desc = "retrieval_count", "satellite retrievals"
    else:
        count_var, count_desc = "n_obs", "input periods"
        if int(out["n_obs"].max()) <= 1 and min_obs > 1:
            LOGGER.warning(
                "Input appears to be ALREADY composited (max n_obs = 1) and "
                "carries no retrieval_count, so a min_obs of %d would mask "
                "every cell. Falling back to min_obs = 1. Export obs_count "
                "alongside hcho_mean from Earth Engine to restore this check.",
                min_obs)
            min_obs = 1

    out["hcho_mean"] = out["hcho_mean"].where(out[count_var] >= min_obs)
    after = int(np.isfinite(out["hcho_mean"]).sum())
    out.attrs.update({
        "freq": freq, "min_obs": int(min_obs), "count_variable": count_var,
        "note": f"cells with {count_var} < min_obs are masked"})

    LOGGER.info("%s composite: %d periods; masked %d of %d cells for "
                "%s (%s) < %d (%.1f%% retained)",
                freq, out.sizes["time"], before - after, before,
                count_var, count_desc, min_obs, 100 * after / max(before, 1))
    if after == 0 and before > 0:
        LOGGER.error("EVERY cell was masked. Check that min_obs matches the "
                     "input's temporal resolution, and that obs_count was "
                     "exported from Earth Engine.")
    return out


def climatology(ds: xr.Dataset, by: str = "month") -> xr.Dataset:
    """
    Per-cell seasonal baseline: the mean HCHO in each calendar month (or DOY).

    This is the reference the anomaly is measured against. It must be
    computed PER CELL, not as a single national mean, because the Thar
    desert and a Kerala forest have entirely different HCHO baselines and a
    national mean would make one of them permanently anomalous.

    CAVEAT TO STATE IN THE REPORT: with one year of data the 'climatology'
    is a single sample of each month, so an anomaly is really a
    departure-from-that-year, not from a climatological norm. Three years
    (Tier 2) is the minimum for the word 'climatology' to be honest.
    """
    var = "hcho_mean" if "hcho_mean" in ds else "hcho"
    n_years = len(np.unique(pd.DatetimeIndex(ds["time"].values).year))
    if n_years < 3:
        LOGGER.warning("Climatology from only %d year(s) of data. An 'anomaly' "
                       "against this is a departure from that year, not from a "
                       "climatological norm. State this in the report; Tier 2 "
                       "(3 years) is the minimum for the word to be honest.",
                       n_years)

    key = f"time.{by}"
    clim = ds[var].groupby(key).mean("time").rename("hcho_clim")
    clim_std = ds[var].groupby(key).std("time").rename("hcho_clim_std")
    clim_n = ds[var].groupby(key).count("time").rename("hcho_clim_n")

    out = xr.merge([clim, clim_std, clim_n])
    out.attrs.update({"by": by, "n_years": int(n_years)})
    LOGGER.info("Climatology by %s: %d groups, from %d year(s)",
                by, out.sizes[by], n_years)
    return out


def anomaly_field(ds: xr.Dataset, clim: xr.Dataset | None = None,
                  by: str = "month", standardise: bool = True) -> xr.Dataset:
    """
    HCHO anomaly: the field with its own per-cell seasonal cycle removed.

    Returns both the absolute anomaly and, with standardise=True, the
    standardised anomaly (z-score against the per-cell, per-month spread):

        anomaly   = HCHO - clim
        z         = (HCHO - clim) / clim_std

    The z-score is what makes cells comparable across India: a +4e15
    molec/cm2 departure is extraordinary over Rajasthan and unremarkable
    over the eastern IGP, and only the standardised form says so.
    """
    var = "hcho_mean" if "hcho_mean" in ds else "hcho"
    clim = clim if clim is not None else climatology(ds, by)

    key = f"time.{by}"
    group = ds[var].groupby(key)
    anom = (group - clim["hcho_clim"]).rename("hcho_anomaly")

    out = xr.Dataset({"hcho_anomaly": anom})
    out[var] = ds[var]
    if "n_obs" in ds:
        out["n_obs"] = ds["n_obs"]

    if standardise:
        std = clim["hcho_clim_std"]
        # Guard a zero/absent spread: a cell with one sample has std = 0 and
        # would otherwise produce an infinite z-score.
        safe = std.where(std > 0)
        out["hcho_anomaly_z"] = (ds[var].groupby(key) - clim["hcho_clim"]
                                 ).groupby(key) / safe
        out["hcho_anomaly_z"] = out["hcho_anomaly_z"].rename("hcho_anomaly_z")

    # netCDF attributes cannot hold a Python bool, so store it as an int.
    out.attrs.update({"by": by, "standardised": int(standardise),
                      "note": "anomaly = value minus per-cell seasonal baseline"})
    finite = int(np.isfinite(out["hcho_anomaly"]).sum())
    LOGGER.info("Anomaly field: %d finite cells; mean %.3g, sd %.3g molec cm-2",
                finite, float(out["hcho_anomaly"].mean(skipna=True)),
                float(out["hcho_anomaly"].std(skipna=True)))
    return out


def spatial_anomaly_field(ds: xr.Dataset, var: str = "hcho_mean",
                          robust: bool = True,
                          standardise: bool = True) -> xr.Dataset:
    """
    SPATIAL anomaly: each cell's departure from the background WITHIN its period.

    WHY THIS EXISTS, AND WHY THE TEMPORAL ANOMALY IS NOT ENOUGH
    -----------------------------------------------------------
    A recurring seasonal source is ABSORBED INTO ITS OWN CLIMATOLOGY. Stubble
    burning happens in Punjab every October, so October's per-cell baseline
    over Punjab already includes the burning enhancement, and the temporal
    anomaly there comes out near zero. Verified on synthetic data carrying a
    known embedded hotspot:

        October climatology inside the burning box : 1.71e16 molec/cm2
        October climatology outside               : 9.00e15
        October TEMPORAL anomaly inside           : ~0        <-- absorbed
        October SPATIAL  anomaly inside           : 8.01e15   <-- recovered

    The two anomalies answer different questions and BOTH are needed:

        TEMPORAL anomaly  "unusual for THIS CELL at this time of year"
                          -> use for the FIRE CORRELATION, where the point is
                             to remove the shared seasonal cycle that would
                             otherwise inflate r
        SPATIAL anomaly   "unusual compared with ITS SURROUNDINGS right now"
                          -> use for HOTSPOT DETECTION of a recurring source,
                             which the temporal anomaly cannot see

    Using the temporal anomaly for hotspot detection is the single easiest
    way to conclude, wrongly, that Punjab is not a hotspot.

    robust=True uses each period's median and MAD rather than mean and
    standard deviation, so the background estimate is not inflated by the
    hotspots being detected.
    """
    if var not in ds:
        var = "hcho_mean" if "hcho_mean" in ds else list(ds.data_vars)[0]
    data = ds[var]
    dims = ("latitude", "longitude")

    if robust:
        centre = data.median(dim=dims, skipna=True)
        spread = (abs(data - centre)).median(dim=dims, skipna=True) * 1.4826
    else:
        centre = data.mean(dim=dims, skipna=True)
        spread = data.std(dim=dims, skipna=True)

    out = xr.Dataset({"hcho_spatial_anomaly": (data - centre)})
    out[var] = data
    if "n_obs" in ds:
        out["n_obs"] = ds["n_obs"]
    if standardise:
        out["hcho_spatial_anomaly_z"] = (data - centre) / spread.where(spread > 0)

    out.attrs.update({
        "method": "robust" if robust else "mean-sd",
        "standardised": int(standardise),
        "note": ("per-period departure from the spatial background; use for "
                 "hotspot detection of recurring sources, since the temporal "
                 "anomaly absorbs them into its own climatology"),
    })
    finite = int(np.isfinite(out["hcho_spatial_anomaly"]).sum())
    LOGGER.info("Spatial anomaly field (%s): %d finite cells; sd %.3g molec cm-2",
                out.attrs["method"], finite,
                float(out["hcho_spatial_anomaly"].std(skipna=True)))
    return out
def regional_series(ds: xr.Dataset, regions: dict[str, tuple] | None = None,
                    var: str = "hcho_mean") -> pd.DataFrame:
    """
    Area-mean time series for named regions, for the seasonal comparison plot.

    Regions are the ones the brief names, plus a clean reference. The
    reference matters: without it you cannot tell a burning signal from a
    national-scale seasonal swing.
    """
    regions = regions or {
        "Punjab":        (73.8, 29.5, 76.9, 32.5),
        "Haryana":       (74.5, 27.6, 77.6, 30.9),
        "Delhi_NCR":     (76.8, 28.2, 77.6, 28.9),
        "Central_IGP":   (79.0, 25.0, 84.0, 28.0),
        "Eastern_IGP":   (84.0, 24.0, 88.5, 27.0),
        "Central_India": (75.0, 21.0, 82.0, 24.5),
        "Reference_Thar": (70.0, 25.0, 73.0, 28.0),
    }
    rows = []
    for name, (lon_min, lat_min, lon_max, lat_max) in regions.items():
        try:
            sub = ds[var].sel(
                latitude=slice(lat_min, lat_max),
                longitude=slice(lon_min, lon_max))
            if sub.sizes.get("latitude", 0) == 0:       # descending latitude
                sub = ds[var].sel(latitude=slice(lat_max, lat_min),
                                  longitude=slice(lon_min, lon_max))
            series = sub.mean(dim=("latitude", "longitude"), skipna=True)
            for t, v in zip(series["time"].values, series.values):
                rows.append({"region": name, "time": pd.Timestamp(t),
                             var: float(v)})
        except Exception as exc:                        # noqa: BLE001
            LOGGER.error("Region %s failed: %s", name, exc)

    out = pd.DataFrame(rows)
    LOGGER.info("Regional series: %d regions x %d periods",
                out["region"].nunique() if not out.empty else 0,
                out["time"].nunique() if not out.empty else 0)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Composite and de-seasonalise HCHO.")
    p.add_argument("--input-dir", default="data/intermediate/gee_grids")
    p.add_argument("--pattern", default="hcho*")
    p.add_argument("--out-dir", default="data/intermediate")
    p.add_argument("--freq", default="monthly",
                   choices=["daily", "8day", "weekly", "monthly", "seasonal"])
    p.add_argument("--min-obs", type=int, default=None)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_hcho_grids(args.input_dir, args.pattern)
    comp = composite(raw, args.freq, args.min_obs)
    comp.to_netcdf(out_dir / f"hcho_composites_{args.freq}.nc")

    clim = climatology(comp)

    # BOTH anomaly fields are written, because they answer different
    # questions and using the wrong one silently breaks Objective 2.
    #   temporal -> fire correlation (removes the shared seasonal cycle)
    #   spatial  -> hotspot detection (a recurring source is absorbed into
    #               its own temporal climatology, so the temporal anomaly
    #               cannot see it)
    anom = anomaly_field(comp, clim)
    anom.to_netcdf(out_dir / f"hcho_anomalies_{args.freq}.nc")

    spatial = spatial_anomaly_field(comp)
    spatial.to_netcdf(out_dir / f"hcho_spatial_anomalies_{args.freq}.nc")
    LOGGER.info("Use hcho_spatial_anomalies_*.nc for hotspot_detect.py and "
                "hcho_anomalies_*.nc for fire_hcho_stats.py.")

    series = regional_series(comp)
    series.to_csv(out_dir / f"hcho_regional_series_{args.freq}.csv", index=False)

    LOGGER.info("Wrote composites, anomalies and regional series to %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
