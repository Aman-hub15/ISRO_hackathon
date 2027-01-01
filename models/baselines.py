"""
baselines.py - Reference predictors every model must beat.

PHASE 6, Stage A. Three baselines, not one.

global_mean  predicts ybar everywhere. Proves almost nothing; R2 = 0 by
             construction.
climatology  predicts the (station, month) training mean. THE REAL BAR.
             Beating it means your features add information beyond location
             and season. Under a GROUPED split it cannot use station
             identity for held-out cities and falls back to the month mean -
             the same handicap the real model faces, which makes the
             comparison fair.
persistence  predicts yesterday's value at the same station. A DIAGNOSTIC,
             not a competitor: it uses the label at t-1, which the real
             model does not have when predicting over a grid. But a model
             that cannot beat persistence is in trouble.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


def global_mean_baseline(train: pd.DataFrame, test: pd.DataFrame,
                         target: str) -> np.ndarray:
    """Predict the training mean for every test row."""
    return np.full(len(test), float(train[target].mean()))


def climatology_baseline(train: pd.DataFrame, test: pd.DataFrame,
                         target: str) -> np.ndarray:
    """
    Predict the (station, month) training mean, with graceful fallback.

    Fallback chain: station-month mean -> station mean -> month mean ->
    global mean. Under a grouped split, held-out stations fall straight
    through to the month mean, which is the CORRECT behaviour: the baseline
    genuinely has no station information there.
    """
    tr = train.copy()
    te = test.copy()
    tr["_month"] = pd.to_datetime(tr["date"]).dt.month
    te["_month"] = pd.to_datetime(te["date"]).dt.month

    sm = tr.groupby(["station_id", "_month"])[target].mean()
    st = tr.groupby("station_id")[target].mean()
    mo = tr.groupby("_month")[target].mean()
    gl = float(tr[target].mean())

    keys = list(zip(te["station_id"], te["_month"]))
    pred = np.array([sm.get(k, np.nan) for k in keys], dtype=float)
    n_fallback = int(np.isnan(pred).sum())

    fill_station = np.array([st.get(s, np.nan) for s in te["station_id"]], dtype=float)
    pred = np.where(np.isnan(pred), fill_station, pred)

    fill_month = np.array([mo.get(m, np.nan) for m in te["_month"]], dtype=float)
    pred = np.where(np.isnan(pred), fill_month, pred)

    pred = np.where(np.isnan(pred), gl, pred)

    LOGGER.info("Climatology baseline: %d/%d test rows used a fallback "
                "(unseen station-month).", n_fallback, len(te))
    return pred


def persistence_baseline(train: pd.DataFrame, test: pd.DataFrame,
                         target: str) -> np.ndarray:
    """Predict yesterday's value at the same station, where available."""
    combined = pd.concat([train, test]).sort_values(["station_id", "date"])
    combined["_lag"] = combined.groupby("station_id")[target].shift(1)
    lookup = combined.set_index(["station_id", "date"])["_lag"]
    keys = list(zip(test["station_id"], test["date"]))
    pred = np.array([lookup.get(k, np.nan) for k in keys], dtype=float)
    return np.where(np.isnan(pred), float(train[target].mean()), pred)


BASELINES = {
    "global_mean": global_mean_baseline,
    "climatology": climatology_baseline,
    "persistence": persistence_baseline,
}
