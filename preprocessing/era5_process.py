"""
era5_process.py - Derive RH and wind from ERA5, aggregate to IST days, and
extract values at station locations.

PHASE 3b. Produces one row per station per IST date, with both 24-hour means
and an overpass-window mean centred on the Sentinel-5P crossing time.

Input  : data/raw/meteorology/era5/era5_single_levels_YYYYMM.nc
         data/raw/cpcb/stations.csv
Output : data/processed/era5_station_daily.csv

Usage
-----
    python -m src.preprocessing.era5_process \
        --era5-dir data/raw/meteorology/era5 \
        --stations data/raw/cpcb/stations.csv \
        --out data/processed/era5_station_daily.csv

Note on ERA5 temporal semantics
-------------------------------
INSTANTANEOUS variables (t2m, d2m, sp, u10, v10, blh) are the value AT that
time. ACCUMULATED variables (tp, ssrd) are the total over the hour ENDING at
that time. They live in the same file and mean different things.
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

IST = "Asia/Kolkata"

def open_many(paths, combine: str = "by_coords"):
    """
    Open several NetCDF files as one Dataset, with or without dask.

    xr.open_mfdataset requires dask. Rather than make dask a hard
    requirement, fall back to opening each file and concatenating along
    time, which is fine for the monthly ERA5 files this project uses.
    """
    import xarray as _xr
    paths = [str(p) for p in paths]
    try:
        return _xr.open_mfdataset(paths, combine=combine)
    except (ImportError, ValueError) as exc:
        logging.getLogger(__name__).info(
            "open_mfdataset unavailable (%s); concatenating %d file(s) "
            "without dask.", type(exc).__name__, len(paths))
        parts = [_xr.open_dataset(p) for p in paths]
        if len(parts) == 1:
            return parts[0]
        return _xr.concat(parts, dim="time").sortby("time")

OVERPASS_UTC = (7, 9)          # 07:00-09:00 UTC == 12:30-14:30 IST


def _normalise_coords(ds: xr.Dataset) -> xr.Dataset:
    """
    Harmonise coordinate names across CDS delivery formats.

    Newer CDS NetCDF files name the time coordinate 'valid_time' and may use
    'lat'/'lon'. Renaming here means no downstream function has to care.
    """
    renames = {}
    for src, dst in (("valid_time", "time"), ("lat", "latitude"), ("lon", "longitude")):
        if src in ds.coords or src in ds.dims:
            renames[src] = dst
    return ds.rename(renames) if renames else ds


def saturation_vapour_pressure(temp_k):
    """
    Magnus-Tetens saturation vapour pressure over water, in hPa.

        es(T) = 6.112 * exp(17.67 * Tc / (Tc + 243.5)),  Tc in degrees Celsius
    """
    tc = temp_k - 273.15
    return 6.112 * np.exp(17.67 * tc / (tc + 243.5))


def add_derived(ds: xr.Dataset) -> xr.Dataset:
    """Add relative humidity, wind speed and meteorological wind direction."""
    ds = _normalise_coords(ds)

    if {"t2m", "d2m"} <= set(ds.data_vars):
        ds["rh"] = (100.0 * saturation_vapour_pressure(ds["d2m"])
                    / saturation_vapour_pressure(ds["t2m"])).clip(0, 100)
        ds["rh"].attrs = {"units": "%", "long_name": "2 m relative humidity (Magnus)"}
    else:
        LOGGER.warning("t2m/d2m absent; relative humidity not derived.")

    if {"u10", "v10"} <= set(ds.data_vars):
        ds["wind_speed"] = np.sqrt(ds["u10"] ** 2 + ds["v10"] ** 2)
        ds["wind_speed"].attrs = {"units": "m s-1", "long_name": "10 m wind speed"}
        # Meteorological convention: the direction the wind blows FROM.
        ds["wind_dir"] = (270.0 - np.degrees(np.arctan2(ds["v10"], ds["u10"]))) % 360.0
        ds["wind_dir"].attrs = {"units": "degrees", "long_name": "10 m wind direction (from)"}

    if "tp" in ds.data_vars:
        ds["precip_mm"] = ds["tp"] * 1000.0      # ERA5 gives metres water equivalent
        ds["precip_mm"].attrs = {"units": "mm", "long_name": "hourly total precipitation"}

    return ds


def to_ist_days(ds: xr.Dataset) -> xr.Dataset:
    """
    Aggregate hourly ERA5 to IST calendar days.

    The project join key is the IST date, because the CPCB AQI is defined on
    an IST calendar day. Aggregating in UTC would offset every meteorological
    daily mean by 5.5 hours relative to the ground observations it is paired
    with - a silent bug that would depress model skill with no obvious cause.
    """
    ds = _normalise_coords(ds)

    # Record the UTC hour BEFORE converting, so the overpass window can be
    # selected on true UTC time rather than reconstructed arithmetic.
    utc_hour = pd.DatetimeIndex(ds["time"].values).hour
    ds = ds.assign_coords(
        time=pd.DatetimeIndex(ds["time"].to_index()).tz_localize("UTC")
             .tz_convert(IST).tz_localize(None))

    mean_vars = [v for v in ("t2m", "d2m", "sp", "u10", "v10", "blh",
                             "rh", "wind_speed", "ssrd") if v in ds.data_vars]
    daily = ds[mean_vars].resample(time="1D").mean()
    daily = daily.rename({v: f"{v}_daily" for v in mean_vars})

    # blh_min matters more than blh_daily for winter accumulation: the
    # nocturnal minimum mixing height governs the episode, not the average.
    if "blh" in ds.data_vars:
        daily["blh_max"] = ds["blh"].resample(time="1D").max()
        daily["blh_min"] = ds["blh"].resample(time="1D").min()
    if "wind_speed" in ds.data_vars:
        daily["wind_speed_max"] = ds["wind_speed"].resample(time="1D").max()
    if "precip_mm" in ds.data_vars:
        daily["precip_mm_daily"] = ds["precip_mm"].resample(time="1D").sum()

    in_window = (utc_hour >= OVERPASS_UTC[0]) & (utc_hour < OVERPASS_UTC[1])
    window = ds.isel(time=np.flatnonzero(in_window))
    ov_vars = [v for v in mean_vars if v in window.data_vars]
    if len(window["time"]) and ov_vars:
        overpass = window[ov_vars].resample(time="1D").mean()
        overpass = overpass.rename({v: f"{v}_overpass" for v in ov_vars})
        out = xr.merge([daily, overpass], join="outer")
    else:
        LOGGER.warning("No hours inside the %02d-%02d UTC overpass window.", *OVERPASS_UTC)
        out = daily

    LOGGER.info("Aggregated to %d IST days with %d variables.",
                out.sizes["time"], len(out.data_vars))
    return out


def extract_at_stations(ds: xr.Dataset, stations: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorised nearest-neighbour extraction at station coordinates.

    Passing DataArrays indexed by a SHARED 'station' dimension makes xarray
    perform pointwise selection rather than the outer product it would build
    from plain lists. That is the difference between N rows and N-squared.
    """
    required = {"station_id", "latitude", "longitude"}
    if not required <= set(stations.columns):
        raise ValueError(f"stations must contain {sorted(required)}")

    ids = stations["station_id"].astype(str).values
    lat = xr.DataArray(stations["latitude"].values.astype(float), dims="station",
                       coords={"station": ids})
    lon = xr.DataArray(stations["longitude"].values.astype(float), dims="station",
                       coords={"station": ids})

    picked = ds.sel(latitude=lat, longitude=lon, method="nearest")
    df = picked.to_dataframe().reset_index()
    df = df.rename(columns={"station": "station_id", "time": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.date
    drop = [c for c in ("latitude", "longitude", "number", "expver") if c in df.columns]
    df = df.drop(columns=drop)
    LOGGER.info("Extracted %d station-days.", len(df))
    return df


def process_files(paths: list[str | Path], stations_csv: str | Path,
                  out_csv: str | Path) -> pd.DataFrame:
    """Full pipeline: open monthly files, derive, aggregate, extract, save."""
    paths = [str(p) for p in paths]
    if not paths:
        raise FileNotFoundError("No ERA5 files given.")
    LOGGER.info("Opening %d ERA5 file(s).", len(paths))

    ds = open_many(paths)
    ds = add_derived(ds)
    daily = to_ist_days(ds).load()

    stations = pd.read_csv(stations_csv)
    stations["station_id"] = stations["station_id"].astype(str).str.strip()
    df = extract_at_stations(daily, stations)

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    LOGGER.info("Wrote %s (%d rows, %d columns).", out_csv, len(df), df.shape[1])
    return df


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Process ERA5 to station-day features.")
    p.add_argument("--era5-dir", default="data/raw/meteorology/era5")
    p.add_argument("--stations", default="data/raw/cpcb/stations.csv")
    p.add_argument("--out", default="data/processed/era5_station_daily.csv")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    files = sorted(Path(args.era5_dir).glob("*.nc"))
    if not files:
        LOGGER.error("No .nc files in %s. Run era5_download.py first.", args.era5_dir)
        return 1
    process_files(files, args.stations, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
