"""
build_master.py - Join CPCB labels, satellite features, ERA5 meteorology and
fire features into the master station-day training table.

PHASE 4 - the difficulty-5 phase. More projects in this domain fail at
collocation than at modelling.

Inputs (all produced by earlier phases)
---------------------------------------
    data/processed/cpcb_daily.csv            cpcb_clean.process_directory
    data/processed/era5_station_daily.csv    era5_process.process_files
    data/raw/gee/satellite_features_*.csv    GEE export
    data/raw/fire/fire_station_features_*.csv
    data/raw/cpcb/stations.csv

Output
------
    data/processed/master_station_day.csv
    data/processed/master_join_report.txt

Usage
-----
    python -m src.collocation.build_master \
        --cpcb data/processed/cpcb_daily.csv \
        --era5 data/processed/era5_station_daily.csv \
        --satellite data/raw/gee/satellite_features_stations_daily.csv \
        --fire data/raw/fire/fire_station_features_2023-10-01_2024-01-31.csv \
        --stations data/raw/cpcb/stations.csv \
        --out data/processed/master_station_day.csv

NOTE: the output of this script is NOT ready for modelling. Run
src.features.engineer afterwards to produce master_features.csv.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

# Minimum contributing pixels before a satellite value is trusted.
MIN_PIXELS = {"no2_col": 5, "hcho_col": 5, "co_col": 5, "aod_055": 3}

FIRE_PREFIXES = ("fire_count_", "fire_frp_")

SENTINEL = -9999.0          # must match gee_extract.SENTINEL


def _normalise_dates(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    Force the date column to a plain Python date object and clean station ids.

    Mismatched date dtypes (datetime64 vs date vs str) are the single most
    common cause of a join that silently returns almost no rows. Every table
    passes through this one enforced entry point.
    """
    if "date" not in df.columns:
        raise ValueError(f"{name} has no 'date' column. Columns: {list(df.columns)}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    bad = int(df["date"].isna().sum())
    if bad:
        LOGGER.warning("%s: dropped %d rows with unparseable dates", name, bad)
        df = df.dropna(subset=["date"])
    if "station_id" in df.columns:
        df["station_id"] = df["station_id"].astype(str).str.strip()
    return df


def _rename_gee_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip the '_mean' suffix the GEE reducer adds; keep '_count' as-is.

    reduceRegions with a combined mean+count reducer produces 'no2_col_mean'
    and 'no2_col_count'. The project schema uses 'no2_col' for the value.
    """
    renames = {c: c[:-5] for c in df.columns if c.endswith("_mean")}
    if renames:
        LOGGER.info("Renamed %d GEE '_mean' columns.", len(renames))
    return df.rename(columns=renames)


def demask_sentinels(df: pd.DataFrame,
                     cols=("no2_col", "hcho_col", "co_col", "aod_055")) -> pd.DataFrame:
    """Convert the GEE export sentinel back to NaN."""
    out = df.copy()
    for c in [c for c in cols if c in out.columns]:
        n = int((out[c] <= SENTINEL + 1).sum())
        out[c] = out[c].mask(out[c] <= SENTINEL + 1)
        if n:
            LOGGER.info("%s: converted %d sentinel values to NaN (no image that day)", c, n)
    return out


def apply_pixel_count_filter(df: pd.DataFrame,
                             thresholds: dict[str, int] = MIN_PIXELS) -> pd.DataFrame:
    """
    Mask satellite values built from too few contributing pixels.

    A radius mean computed from two surviving pixels carries the retrieval
    noise of two pixels, not of forty. Masking prevents the model learning
    from values whose uncertainty is an order of magnitude larger than the
    rest of the column.
    """
    out = df.copy()
    for value_col, min_n in thresholds.items():
        count_col = f"{value_col}_count"
        if value_col not in out.columns or count_col not in out.columns:
            continue
        before = int(out[value_col].notna().sum())
        out[value_col] = out[value_col].where(out[count_col] >= min_n)
        removed = before - int(out[value_col].notna().sum())
        LOGGER.info("Pixel-count filter %-9s (>= %d px): masked %d of %d values",
                    value_col, min_n, removed, before)
    return out


def fill_fire_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fire absence means ZERO detections; satellite absence means UNOBSERVED.

    This asymmetry is deliberate and is the most important fill rule in the
    project. Filling a satellite column with zero would assert the
    atmosphere was clean when in fact it was never seen, and would corrupt
    training. Leaving fire as NaN would discard every genuine zero-fire day,
    which is most of the record.
    """
    out = df.copy()
    fire_cols = [c for c in out.columns if c.startswith(FIRE_PREFIXES)]
    for col in fire_cols:
        n_missing = int(out[col].isna().sum())
        out[col] = out[col].fillna(0.0)
        if n_missing:
            LOGGER.info("Filled %d missing values in %s with 0 (no detections).",
                        n_missing, col)
    return out


def join_sources(cpcb: pd.DataFrame, era5: pd.DataFrame, satellite: pd.DataFrame,
                 fire: pd.DataFrame, stations: pd.DataFrame
                 ) -> tuple[pd.DataFrame, list[str]]:
    """
    Left-join every feature source onto the CPCB label table.

    CPCB is the LEFT table because a row without a label cannot train a
    model. Every join is reported with a match percentage so an unexpected
    drop is visible immediately rather than three phases later.
    """
    report: list[str] = []

    def log_join(df: pd.DataFrame, label: str, matched: int) -> None:
        line = (f"{label:<28} rows={len(df):>7}  matched={matched:>7} "
                f"({100 * matched / max(len(df), 1):5.1f}%)")
        LOGGER.info(line)
        report.append(line)

    master = cpcb.copy()
    log_join(master, "CPCB labels (base)", len(master))

    meta_cols = [c for c in ("station_id", "city", "state", "latitude", "longitude",
                             "station_type", "metro_group") if c in stations.columns]
    master = master.merge(stations[meta_cols], on="station_id", how="left")
    log_join(master, "+ station metadata", int(master["latitude"].notna().sum()))

    unmatched = master.loc[master["latitude"].isna(), "station_id"].unique()
    if len(unmatched):
        LOGGER.error("Stations missing from stations.csv: %s", list(unmatched))
        report.append(f"UNMATCHED STATIONS: {list(unmatched)}")

    sat_value_cols = [c for c in satellite.columns
                      if c not in ("date", "station_id", "city")]
    master = master.merge(satellite[["date", "station_id"] + sat_value_cols],
                          on=["date", "station_id"], how="left")
    probe = next((c for c in ("no2_col", "aod_055") if c in master.columns), None)
    log_join(master, "+ satellite", int(master[probe].notna().sum()) if probe else 0)

    era5_value_cols = [c for c in era5.columns if c not in ("date", "station_id")]
    master = master.merge(era5[["date", "station_id"] + era5_value_cols],
                          on=["date", "station_id"], how="left")
    probe = next((c for c in ("blh_daily", "t2m_daily") if c in master.columns), None)
    log_join(master, "+ meteorology", int(master[probe].notna().sum()) if probe else 0)

    fire_value_cols = [c for c in fire.columns if c not in ("date", "station_id")]
    master = master.merge(fire[["date", "station_id"] + fire_value_cols],
                          on=["date", "station_id"], how="left")
    probe = next((c for c in master.columns if c.startswith("fire_count_")), None)
    log_join(master, "+ fire", int(master[probe].notna().sum()) if probe else 0)

    return master, report


def availability_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column completeness - the first thing to read after a build."""
    return (pd.DataFrame({"n_present": df.notna().sum(),
                          "pct_present": (100.0 * df.notna().mean()).round(1)})
            .sort_values("pct_present"))


def build(cpcb_path, era5_path, satellite_path, fire_path, stations_path,
          out_path, min_label: str = "pm25") -> pd.DataFrame:
    """Full build. Returns the master table and writes it plus a join report."""
    cpcb = _normalise_dates(pd.read_csv(cpcb_path), "cpcb")
    era5 = _normalise_dates(pd.read_csv(era5_path), "era5")
    satellite = _rename_gee_columns(pd.read_csv(satellite_path))
    satellite = _normalise_dates(satellite, "satellite")
    fire = _normalise_dates(pd.read_csv(fire_path), "fire")
    stations = pd.read_csv(stations_path)
    stations["station_id"] = stations["station_id"].astype(str).str.strip()

    satellite = demask_sentinels(satellite)
    satellite = apply_pixel_count_filter(satellite)

    master, report = join_sources(cpcb, era5, satellite, fire, stations)
    master = fill_fire_zeros(master)
    master = master.sort_values(["station_id", "date"]).reset_index(drop=True)

    if min_label and min_label in master.columns:
        before = len(master)
        master = master.dropna(subset=[min_label])
        LOGGER.info("Dropped %d rows with no %s label; %d remain.",
                    before - len(master), min_label, len(master))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(out_path, index=False)

    avail = availability_report(master)
    report_path = out_path.with_name("master_join_report.txt")
    report_path.write_text(
        "JOIN REPORT\n" + "\n".join(report) +
        "\n\nCOLUMN AVAILABILITY\n" + avail.to_string() +
        f"\n\nSTATIONS: {master['station_id'].nunique()}"
        f"\nDATE RANGE: {master['date'].min()} to {master['date'].max()}"
        f"\nROWS: {len(master)}\n"
    )
    LOGGER.info("Wrote %s (%d rows) and %s", out_path, len(master), report_path)
    LOGGER.info("NEXT STEP: run src.features.engineer to produce master_features.csv")
    return master


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build the master station-day table.")
    p.add_argument("--cpcb", required=True)
    p.add_argument("--era5", required=True)
    p.add_argument("--satellite", required=True)
    p.add_argument("--fire", required=True)
    p.add_argument("--stations", required=True)
    p.add_argument("--out", default="data/processed/master_station_day.csv")
    p.add_argument("--min-label", default="pm25",
                   help="Drop rows lacking this label. Pass 'none' to keep all.")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    build(args.cpcb, args.era5, args.satellite, args.fire, args.stations,
          args.out, min_label=("" if args.min_label.lower() == "none" else args.min_label))
    return 0


if __name__ == "__main__":
    sys.exit(main())
