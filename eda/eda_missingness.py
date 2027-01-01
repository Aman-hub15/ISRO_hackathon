"""
eda_missingness.py - Characterise the structure of missing data.

PHASE 5, question 2: is missingness random, or systematic?

Three kinds
-----------
MCAR  completely at random      - reduces sample size only, no bias
MAR   at random given observables - correctable if you model the dependence
MNAR  not at random              - BIASES everything, not correctable

Satellite missingness is MAR at best and MNAR in practice: cloud blocks
retrieval, and cloudy days differ systematically from clear days. Your
model is trained only on clear days and applied only on clear days, so the
product is a CLEAR-SKY AQI, not an all-weather AQI. That sentence belongs
in the report.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

LOGGER = logging.getLogger(__name__)


def missingness_by_column(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column completeness, sorted worst first."""
    return (pd.DataFrame({"n_missing": df.isna().sum(),
                          "pct_missing": (100 * df.isna().mean()).round(1)})
            .sort_values("pct_missing", ascending=False))


def informative_missingness(df: pd.DataFrame, feature: str = "no2_col",
                            label: str = "pm25") -> dict:
    """
    Test whether the label differs on days the feature is missing.

    A significant difference means missingness is INFORMATIVE: the model is
    trained on a biased subsample, and the resulting product applies only to
    conditions resembling that subsample.

    Over the IGP the usual result is that satellite data is MORE available
    on high-pollution days, because winter episodes coincide with clear,
    stagnant, cloud-free conditions. The training set is therefore enriched
    in polluted days - arguably helpful for an AQI product, but it must be
    quantified and stated.
    """
    if feature not in df.columns or label not in df.columns:
        return {"feature": feature, "testable": False, "reason": "column absent"}

    sub = df[[feature, label]].dropna(subset=[label])
    observed = sub.loc[sub[feature].notna(), label]
    missing = sub.loc[sub[feature].isna(), label]

    if len(observed) < 30 or len(missing) < 30:
        LOGGER.info("Too few rows in one group to test %s (observed=%d, missing=%d).",
                    feature, len(observed), len(missing))
        return {"feature": feature, "testable": False,
                "n_observed": len(observed), "n_missing": len(missing)}

    _, p_mw = stats.mannwhitneyu(observed, missing, alternative="two-sided")
    pooled_sd = np.sqrt((observed.var(ddof=1) + missing.var(ddof=1)) / 2)
    cohens_d = ((observed.mean() - missing.mean()) / pooled_sd
                if pooled_sd > 0 else np.nan)

    result = {
        "feature": feature, "testable": True,
        "n_observed": len(observed), "n_missing": len(missing),
        f"{label}_median_when_observed": round(float(observed.median()), 1),
        f"{label}_median_when_missing": round(float(missing.median()), 1),
        "p_value": float(p_mw),
        "cohens_d": round(float(cohens_d), 3) if np.isfinite(cohens_d) else np.nan,
    }

    if p_mw < 0.05 and np.isfinite(cohens_d) and abs(cohens_d) > 0.2:
        LOGGER.warning(
            "%s missingness is INFORMATIVE: %s median %.1f when observed vs "
            "%.1f when missing (d=%.2f, p=%.1e). Report this as a limitation.",
            feature, label, observed.median(), missing.median(), cohens_d, p_mw)
    else:
        LOGGER.info("%s missingness shows no strong association with %s.", feature, label)
    return result


def missingness_by_month(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Monthly availability per column.

    Expect a strong seasonal signal: cloud-limited products lose most data
    in the monsoon and recover in the dry winter.
    """
    work = df.copy()
    work["month"] = pd.to_datetime(work["date"]).dt.to_period("M").astype(str)
    cols = [c for c in columns if c in work.columns]
    if not cols:
        return pd.DataFrame()
    return (work.groupby("month")[cols]
                .apply(lambda g: 100 * g.notna().mean())
                .round(1))


def missingness_by_station(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Per-station availability - identifies stations to drop."""
    cols = [c for c in columns if c in df.columns]
    if not cols:
        return pd.DataFrame()
    out = (df.groupby("station_id")[cols]
             .apply(lambda g: 100 * g.notna().mean())
             .round(1))
    out["n_days"] = df.groupby("station_id").size()
    return out.sort_values(cols[0])
