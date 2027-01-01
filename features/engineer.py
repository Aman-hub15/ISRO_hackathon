"""
engineer.py - Causal, leakage-free feature engineering for the master table.

PHASE 4. Every temporal feature uses information from the current day or
earlier. Every operation is grouped by station so values never cross station
boundaries.

Input  : data/processed/master_station_day.csv   (build_master output)
Output : data/processed/master_features.csv      (what every later phase reads)

Usage
-----
    python -m src.features.engineer \
        --master data/processed/master_station_day.csv \
        --out data/processed/master_features.csv

THE RULE: every temporal feature must be CAUSAL. It may use day d and
earlier, never day d+1. rolling(center=True) is leakage. Forgetting
groupby("station_id") means shift(1) at the first row of station B returns
the last value of station A.
"""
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
    """
    Cyclic encodings and season flags.

    Day of year is circular: 31 December (365) is adjacent to 1 January (1)
    but numerically maximally distant. Mapping onto sin/cos puts them next
    to each other on the unit circle, which linear and neural models need
    and tree models benefit from.
    """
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
    """
    Ratios and corrections that encode known atmospheric physics.

    C_surface ~ column / BLH. Supplying the ratio directly saves the model
    from approximating a division with axis-aligned splits, which is
    expensive in tree models and needs far more data than you have.
    """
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
        # Hygroscopic growth correction. f(RH) = 1/(1 - RH/100) DIVERGES as
        # RH -> 100, so RH is clipped at 95 first; otherwise the feature
        # explodes on exactly the foggy IGP mornings you care about.
        rh = out["rh_daily"].clip(upper=95.0)
        out["aod_rh_corrected"] = out["aod_055"] * (1.0 - rh / 100.0)

    if {"u10_daily", "v10_daily"} <= set(out.columns):
        speed = np.sqrt(out["u10_daily"] ** 2 + out["v10_daily"] ** 2).replace(0, np.nan)
        out["wind_u_norm"] = out["u10_daily"] / speed
        out["wind_v_norm"] = out["v10_daily"] / speed

    if {"hcho_col", "no2_col"} <= set(out.columns):
        # The classical ozone-formation-regime indicator. Links Objective 1
        # (surface O3, which has no usable satellite product) to Objective 2.
        out["hcho_no2_ratio"] = out["hcho_col"] / out["no2_col"].replace(0, np.nan)

    if "blh_daily" in out.columns:
        out["log_blh"] = np.log(out["blh_daily"].clip(lower=1.0))

    return out


def add_lag_features(df: pd.DataFrame, columns=LAG_COLUMNS,
                     lags=(1, 2), roll_windows=(3,),
                     max_gap_days: int = 2) -> pd.DataFrame:
    """
    Causal lag and rolling features, grouped by station and GAP-AWARE.

    A plain shift(lag) across a data gap returns whatever row precedes the
    current one, which may be weeks earlier. Lags spanning more than
    max_gap_days * lag calendar days are invalidated rather than used.

    The groupby is re-created for each operation rather than held in a
    variable, because a groupby object references the frame as it was and
    would not see columns added in between.
    """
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
    """
    Apply every feature stage, reporting which expected outputs were produced.

    strict=True raises when a required engineered column is missing, which
    is what you want in a pipeline. strict=False logs and continues, which
    is what you want while exploring.
    """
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
