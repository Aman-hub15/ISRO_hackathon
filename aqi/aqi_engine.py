from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.aqi.breakpoints import (AVERAGING, BREAKPOINTS, MANDATORY_ONE_OF,
                                 MIN_POLLUTANTS_FOR_AQI, SubIndex, UNITS,
                                 assert_units, category_for_index)

LOGGER = logging.getLogger(__name__)


@dataclass
class AQIResult:
    aqi: float | None
    category: str | None
    dominant_pollutant: str | None
    sub_indices: dict[str, SubIndex] = field(default_factory=dict)
    n_pollutants: int = 0
    valid: bool = False
    reason: str = ""

    def as_row(self) -> dict:
        row: dict = {
            "aqi": self.aqi,
            "aqi_category": self.category,
            "dominant_pollutant": self.dominant_pollutant,
            "n_pollutants": self.n_pollutants,
            "aqi_valid": self.valid,
            "aqi_reason": self.reason,
        }
        for p, si in self.sub_indices.items():
            row[f"subindex_{p}"] = si.sub_index
        return row


def sub_index(pollutant: str, concentration: float,
              check_units: bool = True) -> SubIndex | None:
    if pollutant not in BREAKPOINTS:
        raise KeyError(f"Unknown pollutant '{pollutant}'. Known: {sorted(BREAKPOINTS)}")
    if concentration is None or (isinstance(concentration, float)
                                 and math.isnan(concentration)):
        return None

    concentration = float(concentration)
    if check_units:
        assert_units(pollutant, concentration)

    bands = BREAKPOINTS[pollutant]

    top_bp_hi = bands[-1][1]
    if concentration > top_bp_hi:
        return SubIndex(pollutant, concentration, 500.0, "Severe",
                        UNITS[pollutant], clamped=True)

    for bp_lo, bp_hi, i_lo, i_hi in bands:
        if bp_lo <= concentration <= bp_hi:
            span = bp_hi - bp_lo
            value = (i_lo if span == 0 else
                     (i_hi - i_lo) / span * (concentration - bp_lo) + i_lo)
            return SubIndex(pollutant, concentration, round(value, 2),
                            category_for_index(value), UNITS[pollutant])

    for (lo_a, hi_a, ia_lo, ia_hi), (lo_b, hi_b, ib_lo, ib_hi) in zip(bands, bands[1:]):
        if hi_a < concentration < lo_b:
            span = lo_b - hi_a
            value = (ib_lo - ia_hi) / span * (concentration - hi_a) + ia_hi
            return SubIndex(pollutant, concentration, round(value, 2),
                            category_for_index(value), UNITS[pollutant])

    raise ValueError(f"{pollutant}: concentration {concentration} could not be "
                     f"placed in the breakpoint table.")


def compute_aqi(concentrations: dict[str, float],
                check_units: bool = True,
                require_minimum: bool = True) -> AQIResult:
    subs: dict[str, SubIndex] = {}
    for pollutant, value in concentrations.items():
        if pollutant not in BREAKPOINTS:
            LOGGER.debug("Ignoring unknown pollutant '%s'", pollutant)
            continue
        si = sub_index(pollutant, value, check_units=check_units)
        if si is not None:
            subs[pollutant] = si

    n = len(subs)
    if n == 0:
        return AQIResult(None, None, None, subs, 0, False, "no valid pollutant data")

    has_pm = any(p in subs for p in MANDATORY_ONE_OF)
    if require_minimum:
        if n < MIN_POLLUTANTS_FOR_AQI:
            return AQIResult(None, None, None, subs, n, False,
                             f"only {n} pollutant(s); CPCB requires "
                             f"{MIN_POLLUTANTS_FOR_AQI}")
        if not has_pm:
            return AQIResult(None, None, None, subs, n, False,
                             "no PM2.5 or PM10; CPCB requires at least one")

    dominant = max(subs, key=lambda p: subs[p].sub_index)
    aqi_value = subs[dominant].sub_index

    return AQIResult(aqi=round(aqi_value, 2),
                     category=category_for_index(aqi_value),
                     dominant_pollutant=dominant,
                     sub_indices=subs, n_pollutants=n, valid=True,
                     reason="ok")


def sub_index_array(pollutant: str, values: np.ndarray) -> np.ndarray:
    if pollutant not in BREAKPOINTS:
        raise KeyError(f"Unknown pollutant '{pollutant}'")
    bands = BREAKPOINTS[pollutant]

    xs: list[float] = []
    ys: list[float] = []
    for bp_lo, bp_hi, i_lo, i_hi in bands:
        xs.extend([bp_lo, bp_hi])
        ys.extend([float(i_lo), float(i_hi)])

    values = np.asarray(values, dtype=float)
    out = np.interp(values, xs, ys, left=0.0, right=500.0)
    return np.where(np.isfinite(values), out, np.nan)


def compute_aqi_frame(df: pd.DataFrame,
                      pollutant_cols: dict[str, str] | None = None,
                      require_minimum: bool = True,
                      prefix: str = "") -> pd.DataFrame:
    pollutant_cols = pollutant_cols or {
        p: p for p in BREAKPOINTS if p in df.columns}
    present = {p: c for p, c in pollutant_cols.items() if c in df.columns}
    if not present:
        raise ValueError(f"None of the pollutant columns are in the frame. "
                         f"Looked for {sorted(pollutant_cols.values())}")

    LOGGER.info("Computing AQI over %d rows from %d pollutant(s): %s",
                len(df), len(present), sorted(present))

    out = df.copy()
    sub_matrix = {}
    for pollutant, col in present.items():
        si = sub_index_array(pollutant, out[col].values)
        out[f"{prefix}subindex_{pollutant}"] = np.round(si, 2)
        sub_matrix[pollutant] = si

    names = list(sub_matrix)
    stack = np.vstack([sub_matrix[p] for p in names])

    n_valid = np.sum(np.isfinite(stack), axis=0)
    has_pm = np.zeros(len(out), dtype=bool)
    for p in MANDATORY_ONE_OF:
        if p in sub_matrix:
            has_pm |= np.isfinite(sub_matrix[p])

    with np.errstate(invalid="ignore"):
        aqi = np.nanmax(stack, axis=0)
        dominant_idx = np.full(len(out), -1, dtype=int)
        any_valid = n_valid > 0
        if any_valid.any():
            dominant_idx[any_valid] = np.nanargmax(stack[:, any_valid], axis=0)

    ok = any_valid
    if require_minimum:
        ok = ok & (n_valid >= MIN_POLLUTANTS_FOR_AQI) & has_pm

    out[f"{prefix}aqi"] = np.where(ok, np.round(aqi, 2), np.nan)
    out[f"{prefix}n_pollutants"] = n_valid
    out[f"{prefix}aqi_valid"] = ok
    out[f"{prefix}dominant_pollutant"] = [
        names[i] if (o and i >= 0) else None for i, o in zip(dominant_idx, ok)]
    out[f"{prefix}aqi_category"] = [
        category_for_index(a) if np.isfinite(a) and o else None
        for a, o in zip(out[f"{prefix}aqi"], ok)]

    n_ok = int(ok.sum())
    LOGGER.info("Valid AQI for %d/%d rows (%.1f%%). Rejected rows lack >= %d "
                "pollutants or lack PM2.5/PM10.",
                n_ok, len(out), 100 * n_ok / max(len(out), 1),
                MIN_POLLUTANTS_FOR_AQI)
    if n_ok:
        counts = out.loc[ok, f"{prefix}dominant_pollutant"].value_counts()
        LOGGER.info("Dominant pollutant distribution: %s", counts.to_dict())
    return out


def describe_requirements() -> str:
    lines = ["CPCB National AQI implementation", "=" * 40,
             f"Aggregation      : maximum of sub-indices",
             f"Minimum data     : >= {MIN_POLLUTANTS_FOR_AQI} pollutants, "
             f"at least one of {MANDATORY_ONE_OF}",
             "Averaging periods:"]
    for p, avg in AVERAGING.items():
        lines.append(f"  {p:<5} {avg:<14} ({UNITS[p]})")
    return "\n".join(lines)
