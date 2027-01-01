"""
eda_relationships.py - Bivariate, stratified and decomposed relationship
diagnostics.

PHASE 5, questions 3-5 and 7. This is the heart of the EDA: it answers
whether the physics you are relying on is actually visible in the data.

The critical comparison is r(aod_055, pm25) against r(aod_over_blh, pm25).
If dividing by boundary layer height improves the correlation substantially,
the boundary-layer physics is confirmed and the whole modelling approach is
validated. If it does not, stop and check the BLH extraction before Phase 6.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

LOGGER = logging.getLogger(__name__)

CORE_PAIRS = [
    ("no2_col", "no2"), ("co_col", "co"), ("aod_055", "pm25"),
    ("aod_over_blh", "pm25"), ("aod_rh_corrected", "pm25"),
    ("blh_daily", "pm25"), ("log_blh", "pm25"), ("t2m_daily", "o3"),
    ("wind_speed_daily", "pm25"), ("rh_daily", "pm25"),
    ("no2_col_over_blh", "no2"),
    ("fire_count_100km", "pm25"), ("fire_count_100km", "hcho_col"),
]


def pair_correlations(df: pd.DataFrame, pairs=CORE_PAIRS,
                      min_n: int = 50) -> pd.DataFrame:
    """
    Pearson and Spearman for each physically motivated pair.

    Report BOTH. Pearson measures linear association and is sensitive to
    outliers; Spearman measures monotonic association and is not. A large
    gap between them signals a nonlinear relationship, which is itself an
    argument for tree-based models over linear ones.

    r_detectable is the approximate |r| needed for p<0.05 at this n
    (1.96/sqrt(n)). Anything below it is not distinguishable from zero, and
    at Tier 0 sample sizes that covers a lot of ground.
    """
    rows = []
    for x, y in pairs:
        if x not in df.columns or y not in df.columns:
            continue
        sub = df[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
        n = len(sub)
        if n < min_n:
            rows.append({"x": x, "y": y, "n": n, "pearson_r": np.nan,
                         "spearman_r": np.nan, "p_value": "",
                         "r_detectable": round(1.96 / np.sqrt(max(n, 2)), 3),
                         "note": "too few paired rows"})
            continue
        r_p, p_p = stats.pearsonr(sub[x], sub[y])
        r_s, _ = stats.spearmanr(sub[x], sub[y])
        rows.append({
            "x": x, "y": y, "n": n,
            "pearson_r": round(float(r_p), 3),
            "spearman_r": round(float(r_s), 3),
            "p_value": f"{p_p:.2e}",
            "r_detectable": round(1.96 / np.sqrt(n), 3),
            "note": "nonlinear?" if abs(r_s) - abs(r_p) > 0.10 else "",
        })
    return pd.DataFrame(rows)


def stratified_correlation(df: pd.DataFrame, x: str, y: str,
                           by: str, bins: int = 4) -> pd.DataFrame:
    """
    Correlation between x and y within strata of a third variable.

    The canonical use: does the AOD-PM2.5 relationship strengthen when the
    boundary layer is shallow? Theory says yes - a shallow layer concentrates
    the aerosol column near the ground where the monitor sits, so the column
    becomes a good surface proxy. A deep layer distributes aerosol through a
    thick column that tells you little about its bottom.

    A monotonically DECREASING r across increasing BLH quartiles is one of
    the best results available in this project: it demonstrates the data
    behaves according to atmospheric physics and justifies BLH as a feature
    with an argument rather than an assertion.
    """
    for c in (x, y, by):
        if c not in df.columns:
            LOGGER.warning("stratified_correlation: '%s' absent.", c)
            return pd.DataFrame()

    sub = df[[x, y, by]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < bins * 30:
        LOGGER.warning("Only %d rows for stratified analysis of %s vs %s.",
                       len(sub), x, y)
        return pd.DataFrame()

    sub = sub.copy()
    sub["_stratum"] = pd.qcut(sub[by], q=bins, duplicates="drop")
    rows = []
    for stratum, grp in sub.groupby("_stratum", observed=True):
        if len(grp) < 20:
            continue
        r, p = stats.pearsonr(grp[x], grp[y])
        rows.append({f"{by}_range": str(stratum), "n": len(grp),
                     f"{by}_median": round(float(grp[by].median()), 1),
                     "pearson_r": round(float(r), 3), "p_value": f"{p:.1e}"})
    return pd.DataFrame(rows)


def decompose_correlation(df: pd.DataFrame, x: str, y: str,
                          group: str = "station_id") -> dict:
    """
    Split a pooled correlation into BETWEEN-group and WITHIN-group components.

    A pooled correlation across stations mixes two different effects:
      between : do dirtier cities happen to have lower BLH? (spatial confound)
      within  : does a GIVEN station get dirtier when ITS BLH drops? (mechanism)

    Only the second is the physics you care about, and the two can have
    opposite signs - which is why a pooled correlation near zero often tells
    you nothing at all. For BLH vs PM2.5, always read the within-station
    number.
    """
    for c in (x, y, group):
        if c not in df.columns:
            return {"x": x, "y": y, "testable": False, "reason": f"'{c}' absent"}

    sub = df[[x, y, group]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(sub) < 40:
        LOGGER.warning("Only %d rows; correlation decomposition unreliable.", len(sub))
        return {"x": x, "y": y, "n": len(sub), "testable": False}

    r_pooled, p_pooled = stats.pearsonr(sub[x], sub[y])

    means = sub.groupby(group)[[x, y]].mean()
    if len(means) >= 5:
        r_between, _ = stats.pearsonr(means[x], means[y])
    else:
        r_between = np.nan

    sub["_x"] = sub[x] - sub.groupby(group)[x].transform("mean")
    sub["_y"] = sub[y] - sub.groupby(group)[y].transform("mean")
    valid = (sub["_x"].abs() > 0) | (sub["_y"].abs() > 0)
    if int(valid.sum()) >= 30 and sub.loc[valid, "_x"].std() > 0:
        r_within, p_within = stats.pearsonr(sub.loc[valid, "_x"], sub.loc[valid, "_y"])
    else:
        r_within, p_within = np.nan, np.nan

    dof_within = len(sub) - sub[group].nunique()
    r_crit = 1.96 / np.sqrt(max(dof_within, 2))

    result = {
        "x": x, "y": y, "n": len(sub), "n_groups": int(sub[group].nunique()),
        "r_pooled": round(float(r_pooled), 3), "p_pooled": f"{p_pooled:.1e}",
        "r_between": round(float(r_between), 3) if np.isfinite(r_between) else np.nan,
        "r_within": round(float(r_within), 3) if np.isfinite(r_within) else np.nan,
        "p_within": f"{p_within:.1e}" if np.isfinite(p_within) else "",
        "dof_within": dof_within,
        "r_detectable_at_p05": round(float(r_crit), 3),
    }
    LOGGER.info("%s vs %s | pooled=%.3f between=%.3f within=%.3f "
                "(detectable |r| >= %.3f with dof=%d)",
                x, y, r_pooled, r_between, r_within, r_crit, dof_within)
    return result


def blh_variant_scan(df: pd.DataFrame, target: str = "pm25") -> pd.DataFrame:
    """
    Test every boundary-layer variant against the target.

    The daily MEAN BLH is often the wrong choice. Winter PM2.5 accumulation
    is governed by the shallowest mixing depth, so blh_min frequently
    outperforms blh_daily. blh_overpass matches the satellite sampling time
    and is the right partner for column-to-surface conversion.
    """
    variants = [c for c in ("blh_daily", "blh_min", "blh_max",
                            "blh_overpass", "log_blh") if c in df.columns]
    rows = []
    for v in variants:
        d = decompose_correlation(df, v, target)
        if d.get("testable", True) and "r_within" in d:
            rows.append({"variable": v,
                         **{k: d[k] for k in ("n", "r_pooled", "r_between",
                                              "r_within", "r_detectable_at_p05")}})
    out = pd.DataFrame(rows)
    return out.sort_values("r_within") if not out.empty else out


def seasonal_correlation(df: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    """Correlation by month - reveals when a relationship holds and when it breaks."""
    if x not in df.columns or y not in df.columns:
        return pd.DataFrame()
    work = df[[x, y, "date"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    work["month"] = pd.to_datetime(work["date"]).dt.to_period("M").astype(str)
    rows = []
    for month, grp in work.groupby("month"):
        if len(grp) < 30:
            continue
        r, p = stats.pearsonr(grp[x], grp[y])
        rows.append({"month": month, "n": len(grp),
                     "pearson_r": round(float(r), 3), "p_value": f"{p:.1e}"})
    return pd.DataFrame(rows)


def regional_correlation(df: pd.DataFrame, x: str, y: str,
                         group_col: str = "metro_group") -> pd.DataFrame:
    """Correlation per station group - reveals where a relationship holds."""
    col = group_col if group_col in df.columns else "city"
    if x not in df.columns or y not in df.columns or col not in df.columns:
        return pd.DataFrame()
    work = df[[x, y, col]].replace([np.inf, -np.inf], np.nan).dropna()
    rows = []
    for name, grp in work.groupby(col):
        if len(grp) < 25:
            continue
        r, p = stats.pearsonr(grp[x], grp[y])
        rows.append({col: name, "n": len(grp),
                     "pearson_r": round(float(r), 3), "p_value": f"{p:.1e}"})
    out = pd.DataFrame(rows)
    return out.sort_values("pearson_r", ascending=False) if not out.empty else out


def variance_explained_by_grouping(df: pd.DataFrame, target: str,
                                   group_cols=("station_id", "month")) -> pd.DataFrame:
    """
    How much of the target's variance is explained by GROUP MEANS alone?

        R2_group = 1 - sum((y - group_mean)^2) / sum((y - overall_mean)^2)

    This is the bar every model must clear. If station identity and month
    alone explain 52% of PM2.5 variance, then a model reporting R2 = 0.60
    has added almost nothing - and a random train/test split would have
    hidden that entirely, because it lets the model use station identity.
    """
    if target not in df.columns:
        return pd.DataFrame()
    work = df.dropna(subset=[target]).copy()
    work["month"] = pd.to_datetime(work["date"]).dt.month
    total_ss = float(((work[target] - work[target].mean()) ** 2).sum())
    if total_ss == 0:
        return pd.DataFrame()

    rows = []
    for col in group_cols:
        if col not in work.columns:
            continue
        resid = work[target] - work.groupby(col)[target].transform("mean")
        rows.append({"grouping": col,
                     "n_groups": int(work[col].nunique()),
                     "r2_from_group_mean": round(1 - float((resid ** 2).sum()) / total_ss, 3)})

    if all(c in work.columns for c in group_cols):
        resid = work[target] - work.groupby(list(group_cols))[target].transform("mean")
        rows.append({"grouping": " x ".join(group_cols),
                     "n_groups": int(work.groupby(list(group_cols)).ngroups),
                     "r2_from_group_mean": round(1 - float((resid ** 2).sum()) / total_ss, 3)})

    return pd.DataFrame(rows)


def temporal_mismatch_ceiling(df: pd.DataFrame, daily_col: str = "pm25",
                              overpass_col: str | None = None) -> dict:
    """
    Correlation between the AQI-day statistic and the overpass-window mean.

    This is the HONEST UPPER BOUND on how well a single ~13:30 satellite
    snapshot can constrain the daily quantity the AQI requires, before any
    model, retrieval, collocation or representativeness error enters.

    A model reporting R2 above this number has leakage, not skill.

    The median ratio daily/overpass also confirms the diurnal cycle: the
    satellite samples the deepest, most ventilated part of the day, so the
    daily mean typically exceeds the afternoon mean by ~20-40%.
    """
    overpass_col = overpass_col or f"{daily_col}_overpass"
    if overpass_col not in df.columns:
        LOGGER.warning("%s not present; add overpass_window_daily() in cpcb_clean.",
                       overpass_col)
        return {"testable": False, "reason": f"{overpass_col} absent"}

    sub = df[[daily_col, overpass_col]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 50:
        return {"n": len(sub), "testable": False}

    r_p, _ = stats.pearsonr(sub[daily_col], sub[overpass_col])
    r_s, _ = stats.spearmanr(sub[daily_col], sub[overpass_col])
    ratio = (sub[daily_col] / sub[overpass_col].replace(0, np.nan)).dropna()

    result = {
        "testable": True,
        "n": len(sub),
        "pearson_r": round(float(r_p), 3),
        "spearman_r": round(float(r_s), 3),
        "r_squared_ceiling": round(float(r_p) ** 2, 3),
        "median_daily_over_overpass": round(float(ratio.median()), 3),
    }
    LOGGER.info("Temporal mismatch ceiling for %s: r=%.3f (R2 ceiling %.3f). "
                "Daily mean is %.2fx the overpass-window mean.",
                daily_col, r_p, r_p ** 2, ratio.median())
    return result
