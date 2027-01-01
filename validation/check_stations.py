"""
check_stations.py - Validate the manually created station metadata table.

Run this IMMEDIATELY after editing stations.csv and BEFORE any download or
extraction step. stations.csv is read by four modules; a bad coordinate here
corrupts every downstream table, and fixing a station_id after you have
downloaded 468 CPCB files means renaming 468 files.

Usage
-----
    python -m src.validation.check_stations --stations data/raw/cpcb/stations.csv

Exit code 0 = PASSED. Do not start downloading until you see PASSED.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REQUIRED = ["station_id", "cpcb_station_name", "city", "latitude", "longitude"]
INDIA_BOX = {"lat": (6.0, 38.0), "lon": (68.0, 98.0)}
EARTH_RADIUS_KM = 6371.0088


def _n_decimals(x) -> int:
    s = f"{x}"
    return len(s.split(".")[1]) if "." in s else 0


def validate(path: str | Path) -> int:
    """Return the number of blocking errors. 0 means the file is usable."""
    df = pd.read_csv(path)
    errors: list[str] = []
    warnings: list[str] = []

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        print(f"FATAL: missing required columns {missing}")
        return 1

    # 1. Unique, non-empty station_id
    dup = df[df.duplicated("station_id", keep=False)]
    if len(dup):
        errors.append("Duplicate station_id values:\n"
                      + dup[["station_id", "city"]].to_string(index=False))
    if df["station_id"].isna().any() or (df["station_id"].astype(str).str.strip() == "").any():
        errors.append("Empty station_id present.")

    # 2. Coordinates parse as numbers
    for col in ("latitude", "longitude"):
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad = df[coerced.isna()]
        if len(bad):
            errors.append(f"Non-numeric {col}:\n"
                          + bad[["station_id", col]].to_string(index=False))
        df[col] = coerced
    df = df.dropna(subset=["latitude", "longitude"])
    if df.empty:
        print("FATAL: no rows with usable coordinates.")
        return 1

    # 3. Coordinates inside India
    out_lat = df[~df["latitude"].between(*INDIA_BOX["lat"])]
    out_lon = df[~df["longitude"].between(*INDIA_BOX["lon"])]
    if len(out_lat):
        errors.append("Latitude outside India:\n"
                      + out_lat[["station_id", "latitude"]].to_string(index=False))
    if len(out_lon):
        errors.append("Longitude outside India:\n"
                      + out_lon[["station_id", "longitude"]].to_string(index=False))

    # 4. Transposition detector: a valid longitude sitting in the latitude column
    swapped = df[(df["latitude"] > 38) & (df["latitude"] < 98)]
    if len(swapped):
        errors.append("Latitude looks like a longitude (transposed?):\n"
                      + swapped[["station_id", "latitude", "longitude"]].to_string(index=False))

    # 5. Decimal precision. 4 dp ~ 11 m, 2 dp ~ 1.1 km (tolerable against a
    #    5.5 km pixel), 1 dp ~ 11 km (not acceptable).
    coarse = df[df["latitude"].apply(_n_decimals) < 3]
    if len(coarse):
        warnings.append("Fewer than 3 decimal places (>100 m ambiguity):\n"
                        + coarse[["station_id", "latitude", "longitude"]].to_string(index=False))

    # 6/7. Spatial proximity, using exact chord distance on the unit sphere
    lat, lon = np.radians(df["latitude"].values), np.radians(df["longitude"].values)
    xyz = np.column_stack([np.cos(lat) * np.cos(lon),
                           np.cos(lat) * np.sin(lon), np.sin(lat)])
    ids = df["station_id"].astype(str).values
    cities = df["city"].astype(str).values
    metros = (df["metro_group"].astype(str).values
              if "metro_group" in df.columns else cities)
    tree = cKDTree(xyz)

    chord1 = 2.0 * np.sin(1.0 / (2.0 * EARTH_RADIUS_KM))          # 1 km
    for i, j in tree.query_pairs(r=chord1, output_type="ndarray"):
        errors.append(f"Stations <1 km apart: {ids[i]} and {ids[j]} "
                      f"({cities[i]} / {cities[j]}) - duplicate entry?")

    chord10 = 2.0 * np.sin(10.0 / (2.0 * EARTH_RADIUS_KM))        # 10 km
    for i, j in tree.query_pairs(r=chord10, output_type="ndarray"):
        if cities[i] != cities[j] and metros[i] != metros[j]:
            warnings.append(
                f"{ids[i]} ({cities[i]}) and {ids[j]} ({cities[j]}) are <10 km apart "
                f"but in different groups. Set a shared metro_group or they will "
                f"leak across CV folds.")

    # 8. Grouping diagnostics
    group_col = "metro_group" if "metro_group" in df.columns else "city"
    counts = df[group_col].value_counts()
    if len(counts) and counts.max() > 6:
        warnings.append(f"Group '{counts.idxmax()}' has {counts.max()} stations - "
                        f"it will dominate training.")
    if len(counts) < 8:
        warnings.append(f"Only {len(counts)} groups ({group_col}). Grouped "
                        f"cross-validation needs at least 8 for stable folds.")

    print("=" * 72)
    print(f"STATION FILE VALIDATION: {path}")
    print(f"Stations: {len(df)}   Groups ({group_col}): {df[group_col].nunique()}")
    print(f"Lat range: {df.latitude.min():.4f} to {df.latitude.max():.4f}")
    print(f"Lon range: {df.longitude.min():.4f} to {df.longitude.max():.4f}")
    print("=" * 72)
    for w in warnings:
        print(f"\n[WARNING] {w}")
    for e in errors:
        print(f"\n[ERROR] {e}")
    print("\n" + ("PASSED - file is usable." if not errors
                  else f"FAILED - {len(errors)} error(s) must be fixed."))
    return len(errors)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Validate stations.csv")
    p.add_argument("--stations", default="data/raw/cpcb/stations.csv")
    args = p.parse_args(argv)
    return 1 if validate(args.stations) else 0


if __name__ == "__main__":
    sys.exit(main())
