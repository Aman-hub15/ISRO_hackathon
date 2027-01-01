from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

LOGGER = logging.getLogger(__name__)

MAX_CLOUD_FRACTION = 0.30
MAX_SOLAR_ZENITH = 70.0

MIN_OBS_DAILY = 1
MIN_OBS_WEEKLY = 3
MIN_OBS_MONTHLY = 8
MIN_OBS_SEASONAL = 20


def load_hcho_grids(input_dir: str | Path,
                    pattern: str = "hcho*") -> xr.Dataset:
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
        except Exception as exc:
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
        except Exception:
            continue
    return None


def quality_filter_points(df: pd.DataFrame,
                          max_cloud: float = MAX_CLOUD_FRACTION,
                          max_sza: float = MAX_SOLAR_ZENITH) -> pd.DataFrame:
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
    rule = {"daily": "1D", "8day": "8D", "weekly": "1W",
            "monthly": "1MS", "seasonal": "QS-DEC"}.get(freq)
    if rule is None:
        raise ValueError(f"Unknown freq '{freq}'. "
                         f"Use daily/8day/weekly/monthly/seasonal.")
    if min_obs is None:
        min_obs = {"daily": MIN_OBS_DAILY, "8day": MIN_OBS_WEEKLY,
                   "weekly": MIN_OBS_WEEKLY, "monthly": MIN_OBS_MONTHLY,
                   "seasonal": MIN_OBS_SEASONAL}[freq]

    var = "hcho" if "hcho" in ds else "hcho_mean"
    series = ds[var].resample(time=rule)
    out = xr.Dataset({
        "hcho_mean": series.mean(),
        "hcho_std": series.std(),
        "n_obs": series.count(),
    })
    if "obs_count" in ds:
        out["retrieval_count"] = ds["obs_count"].resample(time=rule).sum()

    before = int(np.isfinite(out["hcho_mean"]).sum())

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
        safe = std.where(std > 0)
        out["hcho_anomaly_z"] = (ds[var].groupby(key) - clim["hcho_clim"]
                                 ).groupby(key) / safe
        out["hcho_anomaly_z"] = out["hcho_anomaly_z"].rename("hcho_anomaly_z")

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
            if sub.sizes.get("latitude", 0) == 0:
                sub = ds[var].sel(latitude=slice(lat_max, lat_min),
                                  longitude=slice(lon_min, lon_max))
            series = sub.mean(dim=("latitude", "longitude"), skipna=True)
            for t, v in zip(series["time"].values, series.values):
                rows.append({"region": name, "time": pd.Timestamp(t),
                             var: float(v)})
        except Exception as exc:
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
