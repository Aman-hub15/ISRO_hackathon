from __future__ import annotations

import logging

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

LOGGER = logging.getLogger(__name__)

SEED = 42

CPCB_LABELS = ("pm25", "pm10", "no2", "so2", "co", "o3", "nh3")

EXCLUDE_ALWAYS = {"date", "station_id", "city", "state", "metro_group",
                  "cpcb_station_name", "station_type", "agency", "pollutants",
                  "active_from", "notes"}

SATELLITE_SUFFIXES = ("_col", "_col_count", "_col_lag1", "_col_lag2",
                      "_col_roll3", "_col_over_blh", "_col_is_missing")


def _impute_scale(estimator, scale: bool = True) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def build_models(log_target: bool = False, include_mlp: bool = False) -> dict[str, object]:
    models: dict[str, object] = {
        "ridge": _impute_scale(Ridge(alpha=1.0, random_state=SEED)),

        "random_forest": _impute_scale(
            RandomForestRegressor(
                n_estimators=500, max_depth=None, min_samples_leaf=3,
                max_features="sqrt", n_jobs=-1, random_state=SEED),
            scale=False),

        "extra_trees": _impute_scale(
            ExtraTreesRegressor(
                n_estimators=500, max_depth=None, min_samples_leaf=3,
                max_features="sqrt", n_jobs=-1, random_state=SEED),
            scale=False),

        "hist_gbr": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_depth=None,
            max_leaf_nodes=31, min_samples_leaf=15,
            l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=25,
            random_state=SEED),

        "svr_rbf": _impute_scale(SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.1)),
    }

    try:
        from xgboost import XGBRegressor
        models["xgboost"] = XGBRegressor(
            n_estimators=600, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, min_child_weight=5,
            random_state=SEED, n_jobs=-1, tree_method="hist")
    except ImportError:
        LOGGER.info("xgboost not installed; skipping. HistGradientBoosting "
                    "covers the same model class.")

    if include_mlp:
        models["mlp"] = build_mlp()

    if log_target:
        models = {
            name: TransformedTargetRegressor(regressor=est,
                                             func=np.log1p, inverse_func=np.expm1)
            for name, est in models.items()
        }
        LOGGER.info("Targets wrapped in log1p/expm1; metrics remain in original units.")

    return models


def build_mlp():
    from sklearn.neural_network import MLPRegressor
    return _impute_scale(MLPRegressor(
        hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3,
        learning_rate_init=1e-3, max_iter=2000,
        early_stopping=True, n_iter_no_change=30,
        validation_fraction=0.15, random_state=SEED))


PARAM_GRIDS = {
    "hist_gbr": {
        "learning_rate": [0.02, 0.05, 0.1],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [5, 15, 30],
        "l2_regularization": [0.0, 1.0, 10.0],
    },
    "random_forest": {
        "model__n_estimators": [300, 500, 800],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_leaf": [1, 3, 8],
        "model__max_features": ["sqrt", 0.3, 0.6],
    },
    "xgboost": {
        "learning_rate": [0.02, 0.05, 0.1],
        "max_depth": [4, 6, 8],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 5, 15],
    },
    "svr_rbf": {
        "model__C": [1.0, 10.0, 100.0],
        "model__gamma": ["scale", 0.01, 0.1],
        "model__epsilon": [0.05, 0.1, 0.2],
    },
}


def select_features(df, target: str, allow_coordinates: bool = False) -> list[str]:
    label_like: set[str] = set()
    for lbl in CPCB_LABELS:
        for c in df.columns:
            if c == lbl or c.startswith(f"{lbl}_"):
                if any(c.endswith(s) for s in SATELLITE_SUFFIXES):
                    continue
                label_like.add(c)

    exclude = set(EXCLUDE_ALWAYS) | label_like
    if not allow_coordinates:
        exclude |= {"latitude", "longitude"}

    features = [c for c in df.columns
                if c not in exclude and df[c].dtype.kind in "fib"]

    overlap = set(features) & label_like
    if overlap:
        raise RuntimeError(f"Label leakage in feature list: {sorted(overlap)}")

    LOGGER.info("Selected %d features for target '%s' (excluded %d columns).",
                len(features), target, len(exclude))
    return sorted(features)
