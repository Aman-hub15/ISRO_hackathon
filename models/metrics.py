"""
metrics.py - Regression metrics and stratified evaluation.

PHASE 6. All metrics are computed in the TARGET'S ORIGINAL UNITS. If you
trained on a log-transformed target, back-transform before calling these -
TransformedTargetRegressor in zoo.py does that automatically.

R2 and r2 are NOT the same thing. R2 penalises bias and scale errors;
r-squared from Pearson does not. A model predicting exactly half the true
value every time has r = 1.0 and R2 deeply negative. Report both - the gap
between them is your systematic error.

Pool out-of-fold predictions BEFORE computing R2. Averaging per-fold R2
gives a different and usually more flattering number, because each fold's
R2 is measured against that fold's own variance.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

LOGGER = logging.getLogger(__name__)


def evaluate(y_true, y_pred, min_n: int = 10) -> dict:
    """Full metric set for one set of predictions."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]

    if len(y_true) < min_n:
        return {"n": len(y_true), "insufficient_data": True}

    resid = y_pred - y_true
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    mean_obs = float(y_true.mean())

    r = (float(stats.pearsonr(y_true, y_pred)[0])
         if np.std(y_pred) > 0 and np.std(y_true) > 0 else np.nan)

    return {
        "n": int(len(y_true)),
        "rmse": float(np.sqrt((resid ** 2).mean())),
        "mae": float(np.abs(resid).mean()),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "pearson_r": r,
        "pearson_r2": r ** 2 if np.isfinite(r) else np.nan,
        "mean_bias": float(resid.mean()),
        "nmb_pct": (100.0 * float(resid.sum()) / (len(y_true) * mean_obs)
                    if mean_obs else np.nan),
        "nrmse_pct": (100.0 * float(np.sqrt((resid ** 2).mean())) / mean_obs
                      if mean_obs else np.nan),
        "mean_obs": mean_obs,
        "mean_pred": float(y_pred.mean()),
        "slope": (float(np.polyfit(y_true, y_pred, 1)[0])
                  if np.std(y_true) > 0 else np.nan),
    }


def evaluate_stratified(df: pd.DataFrame, y_col: str, pred_col: str,
                        by: str, min_n: int = 20) -> pd.DataFrame:
    """
    Metrics computed within strata.

    By station reveals WHERE the model fails - usually traffic-type sites
    with the largest representativeness error. By month reveals WHEN. A
    model with acceptable overall skill that collapses in January is not
    acceptable, because January is when the AQI matters most.
    """
    if by not in df.columns:
        return pd.DataFrame()
    rows = []
    for name, grp in df.groupby(by, observed=True):
        m = evaluate(grp[y_col], grp[pred_col], min_n=min_n)
        if m.get("insufficient_data"):
            continue
        rows.append({by: name, **m})
    out = pd.DataFrame(rows)
    return out.sort_values("r2") if "r2" in out.columns and not out.empty else out


def evaluate_by_concentration(df: pd.DataFrame, y_col: str, pred_col: str,
                              n_bins: int = 4) -> pd.DataFrame:
    """
    Metrics by observed-concentration quartile.

    Regression to the mean is near-universal here: models under-predict high
    values and over-predict low ones. Expect slope < 1 and negative bias in
    the top quartile.

    Quantifying it MATTERS because AQI categories are defined at thresholds:
    systematic under-prediction of extremes means systematically
    under-reporting 'Severe' days, which is a limitation with direct
    consequences for the product's intended use.
    """
    work = df[[y_col, pred_col]].dropna().copy()
    if len(work) < n_bins * 10:
        return pd.DataFrame()
    work["_bin"] = pd.qcut(work[y_col], q=n_bins, duplicates="drop")
    rows = []
    for name, grp in work.groupby("_bin", observed=True):
        m = evaluate(grp[y_col], grp[pred_col])
        if m.get("insufficient_data"):
            continue
        rows.append({"observed_range": str(name), **m})
    return pd.DataFrame(rows)


def comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    """Assemble a model-comparison table sorted by RMSE."""
    if not results:
        return pd.DataFrame()
    df = pd.DataFrame(results).T
    cols = [c for c in ("n", "rmse", "mae", "r2", "pearson_r",
                        "mean_bias", "nmb_pct", "slope") if c in df.columns]
    return df[cols].sort_values("rmse").astype(float).round(3)
