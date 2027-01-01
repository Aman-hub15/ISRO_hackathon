"""
splitters.py - Cross-validation splitters that respect spatial and temporal
structure in environmental data.

PHASE 6. A RANDOM SPLIT ON THIS DATA IS A BUG, NOT A CHOICE.

Two autocorrelation structures make it so. Temporally, PM2.5 at a station
has day-to-day autocorrelation around 0.6-0.8 during episodes, so adjacent
days carry largely the same information. Spatially, several Delhi-NCR
stations sit inside a handful of satellite pixels under identical
meteorology.

Under a random split the model scores well by learning "this is Anand Vihar
in November" from latitude, longitude and day-of-year. The deployment case
is producing AQI over Madhya Pradesh, where no station exists. Only the
GROUPED split simulates that.
"""
from __future__ import annotations

import logging
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator, GroupKFold

LOGGER = logging.getLogger(__name__)


def resolve_group_column(df: pd.DataFrame, preferred: str = "metro_group") -> str:
    """
    Choose the grouping key, preferring metro_group over city.

    metro_group exists because administratively distinct cities can occupy
    one urban area within a single satellite pixel - Delhi, Noida, Gurugram.
    Grouping by city would split such a pair across folds and leak.
    """
    if preferred in df.columns and df[preferred].notna().all():
        return preferred
    if "city" in df.columns:
        LOGGER.warning("'%s' unavailable or incomplete; falling back to 'city'. "
                       "Verify no two cities lie within 10 km of each other.", preferred)
        return "city"
    raise ValueError("No grouping column available. Add metro_group to stations.csv.")


class GroupedCV(BaseCrossValidator):
    """
    Leave-groups-out cross-validation. THE PRIMARY SCHEME.

    Each fold holds out entire metro areas, which is the only split that
    simulates predicting in a region with no monitor.
    """

    def __init__(self, df: pd.DataFrame, n_splits: int = 5,
                 group_col: str | None = None, **kwargs) -> None:
        self.group_col = group_col or resolve_group_column(df)
        self.groups = df[self.group_col].astype(str).values
        n_groups = len(np.unique(self.groups))
        self.n_splits = max(2, min(n_splits, n_groups))
        if self.n_splits < n_splits:
            LOGGER.warning("Only %d groups available; reduced n_splits to %d.",
                           n_groups, self.n_splits)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        yield from GroupKFold(n_splits=self.n_splits).split(X, y, groups=self.groups)


class BlockedTimeCV(BaseCrossValidator):
    """
    Contiguous time-block cross-validation with an EMBARGO.

    Even a temporal split leaks if the boundary is sharp: a 31 December
    training row and a 1 January test row are strongly correlated, and
    *_lag1 / *_lag2 features straddle the boundary explicitly. The embargo
    drops rows within embargo_days of each test block from training.
    """

    def __init__(self, df: pd.DataFrame, n_splits: int = 4,
                 embargo_days: int = 3, **kwargs) -> None:
        self.dates = pd.to_datetime(df["date"]).values.astype("datetime64[D]")
        self.n_splits = n_splits
        self.embargo = np.timedelta64(embargo_days, "D")

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        unique_days = np.unique(self.dates)
        blocks = np.array_split(unique_days, self.n_splits)
        idx = np.arange(len(self.dates))
        for block in blocks:
            if len(block) == 0:
                continue
            lo, hi = block.min(), block.max()
            test_mask = (self.dates >= lo) & (self.dates <= hi)
            embargo_mask = ((self.dates >= lo - self.embargo) &
                            (self.dates <= hi + self.embargo))
            train_idx = idx[~embargo_mask]
            test_idx = idx[test_mask]
            if len(train_idx) == 0 or len(test_idx) == 0:
                continue
            yield train_idx, test_idx


class SpatioTemporalCV(BaseCrossValidator):
    """
    Strictest split: each fold holds out entire GROUPS and an entire TIME BLOCK.

    A test row must satisfy both conditions; training excludes the held-out
    groups everywhere plus the embargoed dates everywhere. This is the number
    to quote for genuinely unseen space-time, and it will be your lowest
    score - which is the point.
    """

    def __init__(self, df: pd.DataFrame, n_splits: int = 4,
                 group_col: str | None = None, embargo_days: int = 3,
                 seed: int = 42, **kwargs) -> None:
        self.group_col = group_col or resolve_group_column(df)
        self.groups = df[self.group_col].astype(str).values
        self.dates = pd.to_datetime(df["date"]).values.astype("datetime64[D]")
        self.n_splits = n_splits
        self.embargo = np.timedelta64(embargo_days, "D")
        self.seed = seed

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        idx = np.arange(len(self.dates))
        rng = np.random.default_rng(self.seed)
        shuffled = rng.permutation(np.unique(self.groups))
        group_folds = np.array_split(shuffled, self.n_splits)
        day_blocks = np.array_split(np.unique(self.dates), self.n_splits)

        for held_groups, block in zip(group_folds, day_blocks):
            if len(held_groups) == 0 or len(block) == 0:
                continue
            lo, hi = block.min(), block.max()
            in_group = np.isin(self.groups, held_groups)
            in_time = (self.dates >= lo) & (self.dates <= hi)
            in_embargo = ((self.dates >= lo - self.embargo) &
                          (self.dates <= hi + self.embargo))

            test_idx = idx[in_group & in_time]
            train_idx = idx[(~in_group) & (~in_embargo)]
            if len(train_idx) < 50 or len(test_idx) < 20:
                LOGGER.warning("Skipping a spatio-temporal fold: train=%d test=%d",
                               len(train_idx), len(test_idx))
                continue
            yield train_idx, test_idx


SCHEMES = {"grouped": GroupedCV, "temporal": BlockedTimeCV,
           "spatiotemporal": SpatioTemporalCV}


def temporal_holdout(df: pd.DataFrame, test_start: str,
                     embargo_days: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """
    Final held-out test set: everything from test_start onward.

    This set is touched ONCE, at the very end, after every modelling decision
    is locked. Using it to choose between models turns it into a validation
    set and destroys its purpose.
    """
    dates = pd.to_datetime(df["date"])
    cutoff = pd.Timestamp(test_start)
    idx = np.arange(len(df))
    test_idx = idx[dates >= cutoff]
    train_idx = idx[dates < cutoff - pd.Timedelta(days=embargo_days)]
    LOGGER.info("Temporal holdout at %s: train=%d, test=%d, embargo=%d days",
                test_start, len(train_idx), len(test_idx), embargo_days)
    return train_idx, test_idx


def audit_split(df: pd.DataFrame, train_idx, test_idx,
                group_col: str | None = None) -> dict:
    """
    Verify a split does not leak. Run on the first fold of every scheme.

    shared_groups MUST be empty for the grouped scheme. If it is not, the
    split is not doing what you think and every metric from it is inflated.
    """
    group_col = group_col or resolve_group_column(df)
    tr, te = df.iloc[train_idx], df.iloc[test_idx]

    shared_groups = set(tr[group_col]) & set(te[group_col])
    shared_stations = set(tr["station_id"]) & set(te["station_id"])
    tr_dates, te_dates = pd.to_datetime(tr["date"]), pd.to_datetime(te["date"])
    overlap_days = len(set(tr_dates.dt.date) & set(te_dates.dt.date))

    report = {
        "n_train": len(tr), "n_test": len(te),
        "group_col": group_col,
        "shared_groups": sorted(shared_groups),
        "n_shared_stations": len(shared_stations),
        "overlapping_dates": overlap_days,
        "train_date_range": (str(tr_dates.min().date()), str(tr_dates.max().date())),
        "test_date_range": (str(te_dates.min().date()), str(te_dates.max().date())),
    }
    if shared_groups:
        LOGGER.error("SPATIAL LEAK: groups in both train and test: %s",
                     sorted(shared_groups))
    return report
