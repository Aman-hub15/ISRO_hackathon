"""
firms_download.py - Download NASA FIRMS active fire detections and aggregate
them to grids and station neighbourhoods.

PHASE 3b. VIIRS 375 m is the primary fire source because it detects small
agricultural fires that MODIS 1 km misses - exactly the Punjab stubble fires
Objective 2 is about.

Prerequisites
-------------
    MAP_KEY from https://firms.modaps.eosdis.nasa.gov/api/
    export FIRMS_MAP_KEY="your_key_here"      # never commit a key

Input  : none (network)
Output : data/raw/fire/firms_<src>_<start>_<end>_raw.csv       (untouched)
         ..._clean.csv                                          (filtered)
         fire_grid_<res>deg_<start>_<end>.csv                   (Objective 2)
         fire_station_features_<start>_<end>.csv                (Objective 1)

Usage
-----
    python -m src.data_acquisition.firms_download \
        --map-key "$FIRMS_MAP_KEY" --source VIIRS_SNPP_SP \
        --bbox 72 21 89 32 --start 2023-10-01 --end 2024-01-31 \
        --stations data/raw/cpcb/stations.csv --outdir data/raw/fire

Interpretation caveats that belong in the report
------------------------------------------------
1. A detection is a 375 m PIXEL containing fire, not a count of fires.
2. Cloud and thick smoke SUPPRESS detections, so counts are biased low
   exactly when burning is most intense.
3. Only two overpasses per satellite per day; fires lit after the afternoon
   pass and out before the night pass are invisible.
Treat fire counts as a LOWER BOUND on burning activity.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date, timedelta
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

LOGGER = logging.getLogger(__name__)

FIRMS_AREA_URL = ("https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
                  "{key}/{src}/{area}/{days}/{day0}")
MAX_DAY_RANGE = 10          # FIRMS area API limit per request
EARTH_RADIUS_KM = 6371.0088

VIIRS_CONFIDENCE_RANK = {"l": 0, "n": 1, "h": 2}


def fetch_window(map_key: str, source: str, bbox, day0: date,
                 n_days: int, timeout: int = 120) -> pd.DataFrame:
    """Fetch one <=10-day window. FIRMS expects area as west,south,east,north."""
    lon_min, lat_min, lon_max, lat_max = bbox
    url = FIRMS_AREA_URL.format(
        key=map_key, src=source,
        area=f"{lon_min},{lat_min},{lon_max},{lat_max}",
        days=n_days, day0=day0.isoformat(),
    )
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()

    text = resp.text.strip()
    if not text or text.lower().startswith(("invalid", "error")):
        raise RuntimeError(f"FIRMS returned an error for {day0}: {text[:200]}")
    if "latitude" not in text.split("\n", 1)[0].lower():
        raise RuntimeError(f"Unexpected FIRMS response for {day0}: {text[:200]}")

    df = pd.read_csv(StringIO(text))
    LOGGER.info("%s %s +%dd: %d detections", source, day0, n_days, len(df))
    return df


def download_range(map_key: str, source: str, bbox, start: date, end: date,
                   pause_s: float = 2.0) -> pd.DataFrame:
    """
    Download an arbitrary date range in <=10-day chunks.

    A failed window is logged and skipped rather than fatal: a single dropped
    connection should not lose the other eleven windows. Rerun the same
    command to retry.
    """
    frames, cursor = [], start
    while cursor <= end:
        n_days = min(MAX_DAY_RANGE, (end - cursor).days + 1)
        try:
            frames.append(fetch_window(map_key, source, bbox, cursor, n_days))
        except Exception as exc:                        # noqa: BLE001
            LOGGER.error("Window starting %s failed: %s", cursor, exc)
        cursor += timedelta(days=n_days)
        time.sleep(pause_s)                             # be polite to a free service

    if not frames:
        raise RuntimeError("No FIRMS data retrieved.")
    return pd.concat(frames, ignore_index=True)


def clean_fires(df: pd.DataFrame, min_confidence: str = "n",
                vegetation_only: bool = True) -> pd.DataFrame:
    """
    Filter and standardise FIRMS detections.

    'type == 0' keeps presumed VEGETATION fires and excludes volcanoes,
    static land sources such as gas flares and brick kilns, and offshore
    detections. Without this filter, industrial heat sources become
    permanent false hotspots in Objective 2 - a disqualifying error in a
    report about biomass burning.
    """
    out = df.copy()
    out.columns = [c.strip().lower() for c in out.columns]

    n0 = len(out)
    if vegetation_only and "type" in out.columns:
        out = out[pd.to_numeric(out["type"], errors="coerce") == 0]
        LOGGER.info("type==0 filter: %d -> %d", n0, len(out))

    if "confidence" in out.columns:
        conf = out["confidence"].astype(str).str.strip().str.lower()
        if conf.isin(VIIRS_CONFIDENCE_RANK).any():      # VIIRS categorical l/n/h
            rank = conf.map(VIIRS_CONFIDENCE_RANK)
            out = out[rank >= VIIRS_CONFIDENCE_RANK[min_confidence]]
        else:                                           # MODIS numeric 0-100
            thresh = {"l": 0, "n": 30, "h": 80}[min_confidence]
            out = out[pd.to_numeric(conf, errors="coerce") >= thresh]
        LOGGER.info("confidence filter (>= '%s'): now %d", min_confidence, len(out))

    # zfill(4) is essential: FIRMS stores 01:30 as the integer 130.
    out["acq_datetime_utc"] = pd.to_datetime(
        out["acq_date"].astype(str) + " " +
        out["acq_time"].astype(str).str.zfill(4),
        format="%Y-%m-%d %H%M", errors="coerce",
    )
    out = out.dropna(subset=["acq_datetime_utc", "latitude", "longitude"])

    # Project convention: the day key is the IST calendar date. A 20:15 UTC
    # night-pass detection labelled 5 Nov belongs to 6 Nov in this database.
    out["date"] = (out["acq_datetime_utc"]
                   .dt.tz_localize("UTC").dt.tz_convert("Asia/Kolkata").dt.date)
    out["frp"] = pd.to_numeric(out.get("frp"), errors="coerce")

    keep = ["date", "acq_datetime_utc", "latitude", "longitude", "frp",
            "confidence", "daynight", "satellite", "instrument"]
    return out[[c for c in keep if c in out.columns]].reset_index(drop=True)


def grid_fires(fires: pd.DataFrame, bbox, resolution: float = 0.1) -> pd.DataFrame:
    """
    Daily fire count and summed FRP per grid cell - the Objective 2 input.

    Cells with no detections are ABSENT from the output, not zero. When
    merging against a full grid later, fillna(0) for fire_count because
    absence of detection genuinely means zero detections. That is the
    opposite of satellite columns, where absence means "not observed".
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    lon_edges = np.arange(lon_min, lon_max + resolution, resolution)
    lat_edges = np.arange(lat_min, lat_max + resolution, resolution)

    out = fires.copy()
    out["lon_bin"] = pd.cut(out["longitude"], lon_edges,
                            labels=lon_edges[:-1] + resolution / 2)
    out["lat_bin"] = pd.cut(out["latitude"], lat_edges,
                            labels=lat_edges[:-1] + resolution / 2)
    out = out.dropna(subset=["lon_bin", "lat_bin"])

    agg = (out.groupby(["date", "lat_bin", "lon_bin"], observed=True)
              .agg(fire_count=("latitude", "size"), frp_sum=("frp", "sum"),
                   frp_mean=("frp", "mean"))
              .reset_index())
    agg = agg.rename(columns={"lat_bin": "latitude", "lon_bin": "longitude"})
    agg["latitude"] = agg["latitude"].astype(float)
    agg["longitude"] = agg["longitude"].astype(float)
    LOGGER.info("Gridded to %d populated cell-days at %.2f deg.", len(agg), resolution)
    return agg


def _to_unit_sphere(lat_deg, lon_deg) -> np.ndarray:
    """Latitude/longitude to 3-D Cartesian on the unit sphere, for KD-tree search."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.column_stack([np.cos(lat) * np.cos(lon),
                            np.cos(lat) * np.sin(lon),
                            np.sin(lat)])


def fires_near_stations(fires: pd.DataFrame, stations: pd.DataFrame,
                        radii_km=(50.0, 100.0, 200.0)) -> pd.DataFrame:
    """
    Fire count and summed FRP within given radii of each station, per day.

    Great-circle distance is handled EXACTLY by searching a KD-tree built on
    unit-sphere Cartesian coordinates: a great-circle distance d corresponds
    to a chord 2*sin(d / 2R). Chord length increases monotonically with
    great-circle distance, so the search returns precisely the points within
    the radius - no approximation, and none of the 14% longitude distortion
    that degree-based filtering would introduce at 30 N.

    The tree is rebuilt per day because "fires within 100 km" must mean
    fires on the SAME day.
    """
    st_xyz = _to_unit_sphere(stations["latitude"].values, stations["longitude"].values)
    st_ids = stations["station_id"].astype(str).values

    rows = []
    for day, grp in fires.groupby("date"):
        tree = cKDTree(_to_unit_sphere(grp["latitude"].values, grp["longitude"].values))
        frp = grp["frp"].fillna(0.0).values
        day_df = pd.DataFrame({"station_id": st_ids, "date": day})
        for radius in radii_km:
            chord = 2.0 * np.sin(radius / (2.0 * EARTH_RADIUS_KM))
            neighbours = tree.query_ball_point(st_xyz, r=chord)
            day_df[f"fire_count_{int(radius)}km"] = [float(len(n)) for n in neighbours]
            day_df[f"fire_frp_{int(radius)}km"] = [
                float(frp[n].sum()) if n else 0.0 for n in neighbours]
        rows.append(day_df)

    if not rows:
        LOGGER.warning("No fire days to process.")
        return pd.DataFrame(columns=["station_id", "date"])

    out = pd.concat(rows, ignore_index=True)
    LOGGER.info("Built %d station-day fire features.", len(out))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Download and aggregate FIRMS active fire data.")
    p.add_argument("--map-key", required=True)
    p.add_argument("--source", default="VIIRS_SNPP_SP",
                   help="VIIRS_SNPP_SP (historical), VIIRS_NOAA20_NRT, MODIS_SP ...")
    p.add_argument("--bbox", nargs=4, type=float, default=[72.0, 21.0, 89.0, 32.0],
                   metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, help="YYYY-MM-DD")
    p.add_argument("--outdir", default="data/raw/fire")
    p.add_argument("--stations", default=None, help="Station CSV for radius features.")
    p.add_argument("--resolution", type=float, default=0.1)
    p.add_argument("--min-confidence", default="n", choices=["l", "n", "h"])
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    raw = download_range(args.map_key, args.source, tuple(args.bbox), start, end)
    raw_path = outdir / f"firms_{args.source}_{args.start}_{args.end}_raw.csv"
    raw.to_csv(raw_path, index=False)
    LOGGER.info("Raw detections saved to %s (%d rows).", raw_path, len(raw))

    fires = clean_fires(raw, min_confidence=args.min_confidence)
    fires.to_csv(outdir / f"firms_{args.source}_{args.start}_{args.end}_clean.csv",
                 index=False)

    grid_fires(fires, tuple(args.bbox), args.resolution).to_csv(
        outdir / f"fire_grid_{args.resolution}deg_{args.start}_{args.end}.csv", index=False)

    if args.stations:
        stations = pd.read_csv(args.stations)
        stations["station_id"] = stations["station_id"].astype(str).str.strip()
        fires_near_stations(fires, stations).to_csv(
            outdir / f"fire_station_features_{args.start}_{args.end}.csv", index=False)

    return 0


if __name__ == "__main__":
    sys.exit(main())
