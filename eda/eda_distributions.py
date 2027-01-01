"""
eda_distributions.py - Distribution diagnostics for the master table.

PHASE 5, question 1: are the distributions physically plausible?
A failure here means a unit or parsing bug upstream, and no model will
rescue it.

Reference ranges below are for the MVP window (Oct 2023 - Jan 2024, IGP).
Departures are not necessarily errors, but they demand an explanation.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

LOGGER = logging.getLogger(__name__)

# Generous plausibility envelopes used to catch unit and parsing bugs.
REFERENCE_RANGES = {
    "pm25": (30, 400),
    "pm10": (60, 800),
    "no2": (5, 200),
    "so2": (1, 100),
    "co": (0.2, 10),              # mg/m3 - a median near 1000 means mg/ug confusion
    "o3": (5, 200),
    "no2_col": (1e14, 1e17),      # molec/cm2 - 1e-4 means mol/m2 not converted
    "hcho_col": (-5e15, 5e16),    # negatives are LEGITIMATE on single L2 pixels
    "co_col": (1e18, 1e19),
    "aod_055": (0.0, 5.0),        # >5 means the 0.001 scale factor applied twice
    "blh_daily": (50, 3000),
    "t2m_daily": (270, 320),      # <200 means degrees Celsius not Kelvin
    "rh_daily": (0, 100),
    "wind_speed_daily": (0, 20),
}


def describe_all(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full distribution summary with skewness and completeness.

    Median matters more than mean here: all pollutant distributions are
    right-skewed, and a mean PM2.5 of 180 with a median of 120 tells you
    the mean is being dragged by episodes.
    """
    numeric = df.select_dtypes(include=[np.number])
    rows = []
    for col in numeric.columns:
        s = numeric[col].replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) < 10:
            continue
        rows.append({
            "column": col,
            "n": len(s),
            "pct_present": round(100 * len(s) / len(df), 1),
            "mean": s.mean(), "median": s.median(), "std": s.std(),
            "min": s.min(), "p05": s.quantile(0.05), "p25": s.quantile(0.25),
            "p75": s.quantile(0.75), "p95": s.quantile(0.95), "max": s.max(),
            "skew": round(float(stats.skew(s)), 2),
            "n_zero": int((s == 0).sum()),
            "n_negative": int((s < 0).sum()),
        })
    return pd.DataFrame(rows).set_index("column") if rows else pd.DataFrame()


def flag_implausible(df: pd.DataFrame, ranges: dict = REFERENCE_RANGES) -> pd.DataFrame:
    """
    Compare medians against physically expected ranges.

    Does not modify data. Tells you which columns to investigate before you
    build anything on them.
    """
    rows = []
    for col, (lo, hi) in ranges.items():
        if col not in df.columns:
            continue
        s = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        if s.empty:
            rows.append({"column": col, "median": np.nan, "expected_lo": lo,
                         "expected_hi": hi, "frac_outside": np.nan,
                         "verdict": "NO DATA"})
            continue
        med = float(s.median())
        frac_out = float(((s < lo) | (s > hi)).mean())
        if med < lo:
            verdict = "MEDIAN BELOW EXPECTED - check units/parsing"
        elif med > hi:
            verdict = "MEDIAN ABOVE EXPECTED - check units/sensor"
        elif frac_out > 0.10:
            verdict = f"{frac_out:.0%} of values outside range - investigate tail"
        else:
            verdict = "ok"
        rows.append({"column": col, "median": med, "expected_lo": lo,
                     "expected_hi": hi, "frac_outside": round(frac_out, 3),
                     "verdict": verdict})
    out = pd.DataFrame(rows)
    if not out.empty:
        for _, r in out[out["verdict"] != "ok"].iterrows():
            LOGGER.warning("%s: %s (median=%.4g)", r["column"], r["verdict"], r["median"])
    return out


def relationship_sanity(df: pd.DataFrame) -> list[str]:
    """
    Physical relationships that MUST hold. A violation means a pipeline bug,
    not an interesting finding.
    """
    problems: list[str] = []

    if {"pm25", "pm10"} <= set(df.columns):
        sub = df[["pm25", "pm10"]].dropna()
        if not sub.empty:
            frac = float((sub["pm25"] > sub["pm10"]).mean())
            if frac > 0.02:
                problems.append(
                    f"PM2.5 exceeds PM10 in {frac:.1%} of rows - columns may be "
                    f"swapped (PM2.5 is a subset of PM10 by definition).")

    if "rh_daily" in df.columns:
        bad = int(((df["rh_daily"] < 0) | (df["rh_daily"] > 100)).sum())
        if bad:
            problems.append(f"{bad} rows with RH outside 0-100 - Magnus formula error.")

    if {"blh_min", "blh_max"} <= set(df.columns):
        sub = df[["blh_min", "blh_max"]].dropna()
        if not sub.empty and bool((sub["blh_min"] > sub["blh_max"]).any()):
            problems.append("blh_min exceeds blh_max - aggregation error.")

    if {"t2m_daily", "d2m_daily"} <= set(df.columns):
        sub = df[["t2m_daily", "d2m_daily"]].dropna()
        if not sub.empty:
            frac = float((sub["d2m_daily"] > sub["t2m_daily"] + 0.5).mean())
            if frac > 0.01:
                problems.append(
                    f"Dewpoint exceeds temperature in {frac:.1%} of rows - "
                    f"physically impossible.")

    for p in problems:
        LOGGER.error(p)
    if not problems:
        LOGGER.info("All physical relationship checks passed.")
    return problems
