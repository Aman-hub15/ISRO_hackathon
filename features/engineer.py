from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

LAG_COLUMNS = ["no2_col", "hcho_col", "co_col", "aod_055",
               "blh_daily", "wind_speed_daily", "precip_mm_daily",
               "fire_count_100km"]

EXPECTED_ENGINEERED = ["doy_sin", "doy_cos", "aod_over_blh",
                       "no2_col_over_blh", "log_blh"]


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dates = pd.to_datetime(out["date"])
    doy = dates.dt.dayofyear
    month = dates.dt.month

    out["doy"] = doy
    out["month"] = month
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    out["is_winter"] = month.isin([11, 12, 1, 2]).astype(int)
    out["is_burning_season"] = month.isin([10, 11]).astype(int)
    return out


def add_physical_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if {"aod_055", "blh_daily"} <= set(out.columns):
        out["aod_over_blh"] = out["aod_055"] / out["blh_daily"].replace(0, np.nan)
    if {"no2_col", "blh_daily"} <= set(out.columns):
        out["no2_col_over_blh"] = out["no2_col"] / out["blh_daily"].replace(0, np.nan)
    if {"aod_055", "blh_overpass"} <= set(out.columns):
        out["aod_over_blh_overpass"] = out["aod_055"] / out["blh_overpass"].replace(0, np.nan)
    if {"co_col", "blh_daily"} <= set(out.columns):
        out["co_col_over_blh"] = out["co_col"] / out["blh_daily"].replace(0, np.nan)

    if {"aod_055", "rh_daily"} <= set(out.columns):
        rh = out["rh_daily"].clip(upper=95.0)
        out["aod_rh_corrected"] = out["aod_055"] * (1.0 - rh / 100.0)

    if {"u10_daily", "v10_daily"} <= set(out.columns):
        speed = np.sqrt(out["u10_daily"] ** 2 + out["v10_daily"] ** 2).replace(0, np.nan)
        out["wind_u_norm"] = out["u10_daily"] / speed
        out["wind_v_norm"] = out["v10_daily"] / speed

    if {"hcho_col", "no2_col"} <= set(out.columns):
        out["hcho_no2_ratio"] = out["hcho_col"] / out["no2_col"].replace(0, np.nan)

    if "blh_daily" in out.columns:
        out["log_blh"] = np.log(out["blh_daily"].clip(lower=1.0))

    return out


def add_lag_features(df: pd.DataFrame, columns=LAG_COLUMNS,
                     lags=(1, 2), roll_windows=(3,),
                     max_gap_days: int = 2) -> pd.DataFrame:
    out = df.sort_values(["station_id", "date"]).reset_index(drop=True).copy()
    out["_date_dt"] = pd.to_datetime(out["date"], errors="coerce")

    if out["_date_dt"].isna().any():
        LOGGER.error("%d rows have unparseable dates; their lags will be NaN.",
                     int(out["_date_dt"].isna().sum()))

    available = [c for c in columns if c in out.columns]
    missing = sorted(set(columns) - set(available))
    if missing:
        LOGGER.warning("Lag columns not present, skipped: %s", missing)
    if not available:
        LOGGER.error("No lag source columns found. Expected any of: %s", sorted(columns))
        return out.drop(columns=["_date_dt"])

    for lag in lags:
        prev_date = out.groupby("station_id", sort=False)["_date_dt"].shift(lag)
        day_gap = (out["_date_dt"] - prev_date).dt.days
        valid = day_gap.le(max_gap_days * lag)
        for col in available:
            lagged = out.groupby("station_id", sort=False)[col].shift(lag)
            out[f"{col}_lag{lag}"] = lagged.where(valid)

    for window in roll_windows:
        for col in available:
            out[f"{col}_roll{window}"] = (
                out.groupby("station_id", sort=False)[col]
                   .rolling(window=window, min_periods=max(2, window - 1))
                   .mean()
                   .reset_index(level=0, drop=True)
            )

    out = out.drop(columns=["_date_dt"])
    n_new = len([c for c in out.columns if "_lag" in c or "_roll" in c])
    LOGGER.info("Added %d lag/rolling features over %d base columns.", n_new, len(available))
    return out


def engineer_all(df: pd.DataFrame, strict: bool = False) -> pd.DataFrame:
    out = add_temporal_features(df)
    out = add_physical_features(out)
    out = add_lag_features(out)

    produced = [c for c in EXPECTED_ENGINEERED if c in out.columns]
    absent = [c for c in EXPECTED_ENGINEERED if c not in out.columns]

    LOGGER.info("Feature engineering: %d columns, %d rows.", out.shape[1], len(out))
    if absent:
        msg = (f"Expected engineered columns not produced: {absent}. "
               f"Check that their source columns exist: aod_055, no2_col, blh_daily.")
        if strict:
            raise RuntimeError(msg)
        LOGGER.error(msg)

    for col in produced:
        n = int(out[col].notna().sum())
        if n == 0:
            LOGGER.error("Column '%s' was created but is entirely null - check its "
                         "inputs for non-overlapping availability.", col)
        else:
            LOGGER.info("  %-22s %d non-null (%.0f%%)", col, n, 100 * n / len(out))

    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Engineer features for the master table.")
    p.add_argument("--master", default="data/processed/master_station_day.csv")
    p.add_argument("--out", default="data/processed/master_features.csv")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    df = pd.read_csv(args.master)
    out = engineer_all(df, strict=args.strict)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    LOGGER.info("Wrote %s (%d rows, %d columns).", args.out, len(out), out.shape[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
