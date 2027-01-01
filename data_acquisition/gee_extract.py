"""
gee_extract.py - Server-side extraction of satellite features at station
locations via Google Earth Engine, exported to Google Drive as CSV.

PHASE 3. Why Earth Engine and not local downloads: the MVP window alone
would be ~290 GB of Level-2 granules to produce a table of ~25,000 rows.
GEE holds the archive and runs the reduction next to the data; you get back
a few megabytes of CSV. The rule is: GEE REDUCES, Python REASONS.

Prerequisites
-------------
    pip install earthengine-api geemap
    earthengine authenticate
    A Google Cloud project registered for Earth Engine.

Input  : data/raw/cpcb/stations.csv  (station_id, city, latitude, longitude)
Output : a CSV in your Google Drive folder, one row per station per day.
         Download it to data/raw/gee/ before running build_master.py.

Usage
-----
    python -m src.data_acquisition.gee_extract \
        --project ee-your-project \
        --stations data/raw/cpcb/stations.csv \
        --start 2023-10-01 --days 123 \
        --radius 10000 --folder gee_exports --monitor

    # Run three times at 5000/10000/25000 to feed the radius sensitivity test.

Important
---------
Earth Engine L3 collections are ALREADY qa-filtered (0.75 tropospheric NO2,
0.50 other products; O3 is NOT filtered). Do not filter twice.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)

AVO_CM2 = 6.02214076e19          # mol m-2 -> molecules cm-2
MAIAC_SCALE = 0.001              # MCD19A2 Optical_Depth_055 scale factor
S5P_GRID_M = 1113.2              # Earth Engine storage grid for S5P L3

# Sentinel written when a source has no image for a day. Unmasked, so
# reduceRegions always emits the property and the column always exists.
# A column that exists and is empty is diagnosable; a column that does not
# exist is invisible, which is exactly the failure mode this prevents.
SENTINEL = -9999.0

SOURCES = {
    # band_name: (collection_id, source_band, multiplicative factor)
    "no2_col":  ("COPERNICUS/S5P/OFFL/L3_NO2",  "tropospheric_NO2_column_number_density",  AVO_CM2),
    "hcho_col": ("COPERNICUS/S5P/OFFL/L3_HCHO", "tropospheric_HCHO_column_number_density", AVO_CM2),
    "co_col":   ("COPERNICUS/S5P/OFFL/L3_CO",   "CO_column_number_density",                AVO_CM2),
    "aod_055":  ("MODIS/061/MCD19A2_GRANULES",  "Optical_Depth_055",                       MAIAC_SCALE),
}


def initialise(project: str) -> None:
    """Authenticate once interactively, then initialise for this project."""
    import ee
    try:
        ee.Initialize(project=project)
    except Exception:                                     # noqa: BLE001
        LOGGER.info("Not authenticated yet; launching interactive flow.")
        ee.Authenticate()
        ee.Initialize(project=project)
    LOGGER.info("Earth Engine initialised for project '%s'.", project)


def audit_sources(start: str, n_days: int, bbox) -> dict[str, int]:
    """
    Report how many images each source contributes over the window.

    Call this BEFORE building the export. A source returning zero images
    produces a fully masked band, reduceRegions emits no property, Earth
    Engine drops the column from the CSV, and the failure only surfaces
    three phases later as a mysterious n=0 correlation. One getInfo() per
    source is cheap insurance.
    """
    import ee
    region = ee.Geometry.Rectangle(list(bbox))
    t0, t1 = ee.Date(start), ee.Date(start).advance(n_days, "day")
    counts: dict[str, int] = {}
    for name, (cid, band, _f) in SOURCES.items():
        try:
            n = int(ee.ImageCollection(cid).select(band)
                      .filterDate(t0, t1).filterBounds(region).size().getInfo())
            counts[name] = n
            LOGGER.info("%-10s %-42s images=%d", name, cid, n)
            if n == 0:
                LOGGER.error("Source '%s' returns ZERO images over this window and "
                             "region. Its column will be empty. Check the "
                             "collection id and band name in the GEE catalog.", name)
        except Exception as exc:                          # noqa: BLE001
            counts[name] = -1
            LOGGER.error("Source '%s' (%s) failed: %s", name, cid, exc)
    return counts


def stations_to_fc(csv_path: str | Path, radius_m: float):
    """
    Build a buffered FeatureCollection from a station CSV.

    Coordinates are validated against India's bounding box and bad rows are
    dropped loudly: CPCB station lists in the wild contain swapped lat/lon,
    zeros and typos, and a station at (0, 0) silently poisons a training set.
    """
    import ee
    df = pd.read_csv(csv_path)
    required = {"station_id", "city", "latitude", "longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Station file is missing columns: {sorted(missing)}")

    before = len(df)
    df = df.dropna(subset=["latitude", "longitude"])
    df = df[df["latitude"].between(6, 38) & df["longitude"].between(68, 98)]
    if len(df) < before:
        LOGGER.warning("Dropped %d stations with missing or non-Indian coordinates.",
                       before - len(df))
    if df.empty:
        raise ValueError("No usable stations remain.")

    features = [
        ee.Feature(
            ee.Geometry.Point([float(r.longitude), float(r.latitude)]).buffer(radius_m),
            {"station_id": str(r.station_id), "city": str(r.city)},
        )
        for r in df.itertuples(index=False)
    ]
    LOGGER.info("Built %d station footprints of radius %.0f m.", len(features), radius_m)
    return ee.FeatureCollection(features)


def _safe_mean(collection_id: str, band: str, factor: float, t0, t1, out_name: str):
    """
    Daily mean that returns an UNMASKED sentinel image when the day is empty.

    Days with no overpass over a station are normal. The band structure must
    stay constant across all days or flatten() produces a ragged table and
    Earth Engine silently drops properties.
    """
    import ee
    sub = ee.ImageCollection(collection_id).select(band).filterDate(t0, t1)
    img = ee.Image(ee.Algorithms.If(
        sub.size().gt(0),
        sub.mean().multiply(factor),
        ee.Image.constant(SENTINEL),
    ))
    return img.rename(out_name).toFloat()


def daily_stack(t0):
    """One image per day with one band per source; bands are always present."""
    t1 = t0.advance(1, "day")
    bands = [_safe_mean(cid, band, factor, t0, t1, name)
             for name, (cid, band, factor) in SOURCES.items()]
    stack = bands[0]
    for extra in bands[1:]:
        stack = stack.addBands(extra)
    return stack


def build_samples(footprints, start: str, n_days: int):
    """
    Server-side station x day sample table with means and pixel counts.

    The *_count columns are exported for EVERY variable. A mean built from
    four grid cells is a candidate for exclusion; without the count you
    cannot distinguish "clean air" from "almost no data".
    """
    import ee
    start_date = ee.Date(start)
    reducer = ee.Reducer.mean().combine(reducer2=ee.Reducer.count(), sharedInputs=True)

    def one_day(offset):
        t0 = start_date.advance(ee.Number(offset), "day")
        return (daily_stack(t0)
                .reduceRegions(collection=footprints, reducer=reducer,
                               scale=S5P_GRID_M, tileScale=4)
                .map(lambda f: f.set("date", t0.format("YYYY-MM-dd")).setGeometry(None)))

    return ee.FeatureCollection(ee.List.sequence(0, n_days - 1).map(one_day)).flatten()


def export_samples(samples, description: str, folder: str, monitor: bool = False):
    """Start a Drive export task and optionally block until it finishes."""
    import ee
    selectors = ["date", "station_id", "city"]
    for name in SOURCES:
        selectors += [f"{name}_mean", f"{name}_count"]

    task = ee.batch.Export.table.toDrive(
        collection=samples, description=description, folder=folder,
        fileNamePrefix=description, fileFormat="CSV", selectors=selectors,
    )
    task.start()
    LOGGER.info("Export task '%s' started (id=%s).", description, task.id)

    if monitor:
        while task.active():
            LOGGER.info("  ... task state: %s", task.status().get("state"))
            time.sleep(30)
        status = task.status()
        LOGGER.info("Task finished with state '%s'.", status.get("state"))
        if status.get("state") != "COMPLETED":
            LOGGER.error("Failure: %s", status.get("error_message"))
    return task


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Extract satellite features at CPCB stations via GEE.")
    p.add_argument("--project", required=True, help="Your Earth Engine Cloud project id.")
    p.add_argument("--stations", default="data/raw/cpcb/stations.csv")
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--days", type=int, required=True)
    p.add_argument("--radius", type=float, default=10000.0)
    p.add_argument("--bbox", nargs=4, type=float, default=[72.0, 21.0, 89.0, 32.0],
                   metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    p.add_argument("--folder", default="gee_exports")
    p.add_argument("--description", default=None)
    p.add_argument("--monitor", action="store_true")
    p.add_argument("--skip-audit", action="store_true")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    initialise(args.project)

    if not args.skip_audit:
        counts = audit_sources(args.start, args.days, tuple(args.bbox))
        if any(v == 0 for v in counts.values()):
            LOGGER.error("At least one source is empty. Fix it before exporting, "
                         "or pass --skip-audit to proceed anyway.")
            return 1

    footprints = stations_to_fc(args.stations, args.radius)
    samples = build_samples(footprints, args.start, args.days)

    description = args.description or (
        f"satellite_features_{args.start}_{args.days}d_r{int(args.radius)}m")
    export_samples(samples, description, args.folder, monitor=args.monitor)
    LOGGER.info("When the task completes, download the CSV from Drive folder "
                "'%s' into data/raw/gee/", args.folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
