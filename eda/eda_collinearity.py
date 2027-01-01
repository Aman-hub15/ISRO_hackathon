from __future__ import annotations

import logging

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


def correlation_matrix(df: pd.DataFrame, columns: list[str],
                       threshold: float = 0.85
                       ) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = [c for c in columns if c in df.columns]
    if not cols:
        return pd.DataFrame(), pd.DataFrame()
    corr = df[cols].replace([np.inf, -np.inf], np.nan).corr(method="spearman")

    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) >= threshold:
                pairs.append({"feature_a": a, "feature_b": b,
                              "spearman_r": round(float(r), 3)})
    pairs_df = (pd.DataFrame(pairs).sort_values("spearman_r", key=abs, ascending=False)
                if pairs else
                pd.DataFrame(columns=["feature_a", "feature_b", "spearman_r"]))

    if len(pairs_df):
        LOGGER.warning("%d feature pairs with |r| >= %.2f. Feature importance will "
                       "be split arbitrarily between them.", len(pairs_df), threshold)
    return corr, pairs_df


def compute_vif(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    cols = [c for c in columns if c in df.columns]
    X = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    if len(X) < len(cols) * 5:
        LOGGER.warning("Only %d complete rows for %d features; VIF unreliable.",
                       len(X), len(cols))
        return pd.DataFrame()

    Xv = X.values.astype(float)
    std = Xv.std(axis=0)
    Xv = (Xv - Xv.mean(axis=0)) / np.where(std == 0, 1.0, std)

    rows = []
    for j, name in enumerate(cols):
        y = Xv[:, j]
        others = np.delete(Xv, j, axis=1)
        design = np.column_stack([np.ones(len(others)), others])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        resid = y - design @ beta
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else 0.0
        vif = np.inf if r2 >= 0.9999 else 1.0 / (1.0 - r2)
        rows.append({"feature": name, "r_squared": round(r2, 4),
                     "vif": round(vif, 2) if np.isfinite(vif) else np.inf})

    out = pd.DataFrame(rows).sort_values("vif", ascending=False)
    high = out[out["vif"] > 10]
    if len(high):
        LOGGER.warning("VIF > 10 for: %s", list(high["feature"]))
    return out


def suggest_feature_pruning(pairs: pd.DataFrame,
                            keep_preference: list[str] | None = None) -> list[str]:
    if pairs is None or pairs.empty:
        return []
    preference = keep_preference or [
        "aod_over_blh", "no2_col_over_blh", "blh_daily", "blh_min",
        "t2m_daily", "rh_daily", "wind_speed_daily", "fire_count_100km",
        "aod_055", "no2_col", "hcho_col", "co_col",
    ]
    drop: set[str] = set()
    for _, row in pairs.iterrows():
        a, b = row["feature_a"], row["feature_b"]
        if a in drop or b in drop:
            continue
        rank_a = preference.index(a) if a in preference else 999
        rank_b = preference.index(b) if b in preference else 999
        drop.add(b if rank_a <= rank_b else a)
    LOGGER.info("Suggested drops (%d): %s", len(drop), sorted(drop))
    return sorted(drop)
