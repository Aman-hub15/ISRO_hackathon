"""
interpret.py - Physically meaningful model interpretation.

PHASE 6. Two things here matter more than the rest.

GROUPED permutation importance. feature_importances_ on a tree ensemble is
impurity-based and biased toward high-cardinality continuous features. Use
permutation importance on held-out data instead. But with correlated
features - and Phase 5 showed you have many - permutation importance splits
credit arbitrarily, so permute GROUPS of related features together.

PARTIAL DEPENDENCE ON BLH is the gate for Phase 7. A model with good R2
that predicts HIGHER PM2.5 under a DEEPER boundary layer has learned a
spurious correlation and will fail catastrophically where you cannot
validate it. Do not generate maps from such a model.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

LOGGER = logging.getLogger(__name__)

FEATURE_GROUPS = {
    "aerosol_column": ["aod_055", "aod_over_blh", "aod_rh_corrected",
                       "aod_over_blh_overpass", "aod_055_lag1", "aod_055_lag2",
                       "aod_055_roll3", "aod_055_is_missing"],
    "no2_column": ["no2_col", "no2_col_over_blh", "no2_col_lag1",
                   "no2_col_lag2", "no2_col_roll3", "no2_col_is_missing"],
    "hcho_column": ["hcho_col", "hcho_no2_ratio", "hcho_col_lag1",
                    "hcho_col_lag2", "hcho_col_roll3", "hcho_col_is_missing"],
    "co_column": ["co_col", "co_col_over_blh", "co_col_lag1",
                  "co_col_lag2", "co_col_roll3", "co_col_is_missing"],
    "boundary_layer": ["blh_daily", "blh_min", "blh_max", "blh_overpass",
                       "log_blh", "blh_daily_lag1", "blh_daily_lag2",
                       "blh_daily_roll3"],
    "thermo": ["t2m_daily", "t2m_overpass", "d2m_daily", "rh_daily",
               "rh_overpass", "sp_daily", "ssrd_daily"],
    "wind": ["u10_daily", "v10_daily", "wind_speed_daily", "wind_speed_max",
             "wind_dir_daily", "wind_u_norm", "wind_v_norm",
             "wind_speed_daily_lag1", "wind_speed_daily_roll3"],
    "precipitation": ["precip_mm_daily", "precip_mm_daily_lag1",
                      "precip_mm_daily_lag2", "precip_mm_daily_roll3"],
    "fire": ["fire_count_50km", "fire_count_100km", "fire_count_200km",
             "fire_frp_50km", "fire_frp_100km", "fire_frp_200km",
             "fire_count_100km_lag1", "fire_count_100km_lag2",
             "fire_count_100km_roll3"],
    "season": ["doy_sin", "doy_cos", "month_sin", "month_cos", "doy", "month",
               "is_winter", "is_burning_season"],
    "geography": ["latitude", "longitude"],
}


def grouped_permutation_importance(model, X: pd.DataFrame, y: np.ndarray,
                                   n_repeats: int = 10, seed: int = 42) -> pd.DataFrame:
    """
    Permute physically related features together.

    Permuting 'aod_055' alone barely hurts a model that also has
    'aod_over_blh', so single-feature importance UNDERSTATES the aerosol
    column. Permuting the whole group measures what the aerosol information
    is actually worth.

    If 'season' ranks first, the model is a calendar, not a physics
    emulator - which is a finding, and a reason to look harder at satellite
    availability.
    """
    rng = np.random.default_rng(seed)
    base = float(model.score(X, y))
    rows = []
    for group, members in FEATURE_GROUPS.items():
        present = [f for f in members if f in X.columns]
        if not present:
            continue
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            for f in present:
                Xp[f] = rng.permutation(Xp[f].values)
            drops.append(base - float(model.score(Xp, y)))
        rows.append({"group": group, "n_features": len(present),
                     "importance_mean": float(np.mean(drops)),
                     "importance_std": float(np.std(drops))})
    out = pd.DataFrame(rows)
    return out.sort_values("importance_mean", ascending=False) if not out.empty else out


def single_permutation_importance(model, X: pd.DataFrame, y: np.ndarray,
                                  n_repeats: int = 10, seed: int = 42) -> pd.DataFrame:
    """Standard per-feature permutation importance, for the detailed figure."""
    r = permutation_importance(model, X, y, n_repeats=n_repeats,
                               random_state=seed, n_jobs=-1)
    return (pd.DataFrame({"feature": X.columns,
                          "importance_mean": r.importances_mean,
                          "importance_std": r.importances_std})
            .sort_values("importance_mean", ascending=False))


def physical_consistency_check(model, X: pd.DataFrame,
                               feature: str = "blh_daily",
                               n_points: int = 25) -> pd.DataFrame:
    """
    Partial dependence: does the model reproduce known physics?

    For boundary layer height the model MUST show a DECREASING relationship
    with surface concentration, because deeper mixing dilutes. If it does
    not, the model has fitted a statistical artefact rather than the
    dilution mechanism, and its predictions over unmonitored regions cannot
    be trusted.

    THIS IS THE GATE FOR PHASE 7.
    """
    if feature not in X.columns:
        LOGGER.warning("%s not in features.", feature)
        return pd.DataFrame()

    lo, hi = X[feature].quantile(0.02), X[feature].quantile(0.98)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        LOGGER.warning("%s has no usable range for partial dependence.", feature)
        return pd.DataFrame()

    grid = np.linspace(lo, hi, n_points)
    rows = []
    for value in grid:
        Xm = X.copy()
        Xm[feature] = value
        rows.append({feature: float(value),
                     "mean_prediction": float(np.mean(model.predict(Xm)))})

    out = pd.DataFrame(rows)
    slope = float(np.polyfit(out[feature], out["mean_prediction"], 1)[0])
    direction = "decreasing" if slope < 0 else "increasing"
    LOGGER.info("Partial dependence on %s is %s (slope=%.4g).", feature, direction, slope)
    if feature.startswith("blh") and slope >= 0:
        LOGGER.error("PHYSICAL INCONSISTENCY: predicted concentration INCREASES with "
                     "boundary layer height. Do not proceed to grid inference "
                     "until this is understood.")
    out.attrs["slope"] = slope
    out.attrs["physically_consistent"] = bool(slope < 0) if feature.startswith("blh") else None
    return out


def plot_importance(imp: pd.DataFrame, out_path, title: str = "",
                    label_col: str = "group") -> None:
    """Horizontal bar chart of importances with error bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    if imp is None or imp.empty:
        return
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 0.42 * len(imp) + 1.6))
    y = np.arange(len(imp))[::-1]
    ax.barh(y, imp["importance_mean"],
            xerr=imp.get("importance_std"), color="#4a6fa5",
            error_kw=dict(ecolor="#39506f", lw=1))
    ax.set_yticks(y)
    ax.set_yticklabels(imp[label_col], fontsize=8)
    ax.set_xlabel("drop in R2 when permuted")
    ax.set_title(title or "Permutation importance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    LOGGER.info("Importance figure written: %s", out_path)
