"""
zoo.py - Model definitions as leakage-safe scikit-learn pipelines.

PHASE 6, Stage B. Every transformer lives INSIDE the pipeline so it is
fitted on the training fold only. A scaler or imputer fitted on the full
dataset leaks test-set statistics into training - subtle, real, and
trivially avoidable.

THE MISSING-DATA DECISION COMES BEFORE MODEL CHOICE.
Satellite columns are 40-60% missing. That determines which algorithms are
viable:
  drop incomplete rows -> training set falls to ~40%, becomes clear-sky only
  impute               -> median imputation destroys the signal you model
  native NaN handling  -> model learns a default direction per split  <-- USE

HistGradientBoosting (stdlib sklearn), XGBoost and LightGBM support NaN
natively. Random Forest, Extra Trees and SVR do not, so they are wrapped
with an imputer.
"""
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

# Satellite column suffixes that are LEGITIMATE features even though their
# names begin with a pollutant name.
SATELLITE_SUFFIXES = ("_col", "_col_count", "_col_lag1", "_col_lag2",
                      "_col_roll3", "_col_over_blh", "_col_is_missing")


def _impute_scale(estimator, scale: bool = True) -> Pipeline:
    """Wrap an estimator that cannot handle NaN."""
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def build_models(log_target: bool = False, include_mlp: bool = False) -> dict[str, object]:
    """
    Return the model zoo.

    log_target wraps each estimator in TransformedTargetRegressor with a
    log1p/expm1 pair: the transform is applied to y internally and
    predictions are back-transformed automatically, so ALL METRICS STAY IN
    ORIGINAL UNITS. Use it for right-skewed targets such as PM2.5.

    Caveat worth reporting: expm1 of a mean is not a mean, so the
    back-transform returns approximately the median and is biased low for
    the mean. Report both transformed and untransformed results.
    """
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

        # Native NaN support: no imputation, no indicator inflation, no scaling.
        # Usually the winner on tabular data of this size.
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
    """
    Small MLP, included so the comparison table is complete.

    Expected to UNDERPERFORM gradient boosting at n~2000. Included as
    evidence for the methodology section, not as a serious candidate: the
    established result on tabular data is that gradient-boosted trees
    outperform neural networks below roughly 10,000 samples.
    """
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
    """
    Build the feature list, excluding every source of leakage.

    Exclusions, in order of danger
    ------------------------------
    1. All CPCB pollutant columns and their derivatives. Using ground NO2 to
       predict ground PM2.5 produces a model that CANNOT BE DEPLOYED, since
       neither is available where you want to predict.
    2. Label completeness counters (*_n_hours, *_n_windows), which describe
       the label's construction.
    3. Overpass-window ground values - label-derived diagnostics.
    4. Optionally latitude/longitude. Under a grouped split these let the
       model interpolate between nearby training cities, which inflates
       apparent skill and obscures whether the physics was learned. Excluded
       by default; enable once to quantify the geography contribution.
    """
    label_like: set[str] = set()
    for lbl in CPCB_LABELS:
        for c in df.columns:
            if c == lbl or c.startswith(f"{lbl}_"):
                if any(c.endswith(s) for s in SATELLITE_SUFFIXES):
                    continue                          # satellite columns are fine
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
