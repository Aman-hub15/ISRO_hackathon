"""
aqi_engine.py - The CPCB National AQI, implemented exactly as published.

PHASE 7. Pure functions, unit-checked, validated against CPCB's own worked
examples in tests/test_aqi.py. No data loading, no I/O, no side effects -
this module is the one piece of the project that must be provably correct,
so it is kept small enough to audit by eye.

THE MATHEMATICS
---------------
Each pollutant gets a sub-index by LINEAR INTERPOLATION inside the
breakpoint band its concentration falls in:

    I_p = (I_HI - I_LO) / (BP_HI - BP_LO) * (C_p - BP_LO) + I_LO

where for pollutant p:
    C_p           the measured concentration
    BP_LO, BP_HI  the band's concentration limits
    I_LO,  I_HI   the band's index limits

The overall AQI is the MAXIMUM of the available sub-indices, not an average:

    AQI = max(I_p)  over available p

and the DOMINANT POLLUTANT is the argmax. The maximum operator is what makes
the AQI protective: if one pollutant is in the "Poor" band, the AQI is Poor
even if the other seven are benign.

Usage
-----
    from src.aqi.aqi_engine import compute_aqi

    result = compute_aqi({"pm25": 145.0, "pm10": 280.0, "no2": 52.0,
                          "co": 1.8, "o3": 44.0})
    result.aqi                 -> 324.0
    result.category            -> 'Very poor'
    result.dominant_pollutant  -> 'pm25'
    result.sub_indices['pm10'].sub_index -> 229.0
"""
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
    """
    One station-day (or one grid cell-day) AQI result.

    aqi is None when the CPCB minimum-data rule is not met. The sub_indices
    are still returned in that case, because CPCB reports individual
    sub-indices even when the data are inadequate to form an overall AQI.
    """
    aqi: float | None
    category: str | None
    dominant_pollutant: str | None
    sub_indices: dict[str, SubIndex] = field(default_factory=dict)
    n_pollutants: int = 0
    valid: bool = False
    reason: str = ""

    def as_row(self) -> dict:
        """Flatten to a dict suitable for a DataFrame row."""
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
    """
    Sub-index for one pollutant at one concentration.

    Returns None for a missing (NaN) concentration.

    Concentrations above the top breakpoint are CLAMPED to 500 and flagged
    with clamped=True rather than extrapolated. CPCB's table ends at 500 and
    linear extrapolation beyond it has no published basis - but a Delhi
    winter PM2.5 of 450 ug/m3 is real and must still produce 'Severe', so
    silently dropping it would be worse.
    """
    if pollutant not in BREAKPOINTS:
        raise KeyError(f"Unknown pollutant '{pollutant}'. Known: {sorted(BREAKPOINTS)}")
    if concentration is None or (isinstance(concentration, float)
                                 and math.isnan(concentration)):
        return None

    concentration = float(concentration)
    if check_units:
        assert_units(pollutant, concentration)

    bands = BREAKPOINTS[pollutant]

    # Above the top band: clamp to 500 rather than extrapolate.
    top_bp_hi = bands[-1][1]
    if concentration > top_bp_hi:
        return SubIndex(pollutant, concentration, 500.0, "Severe",
                        UNITS[pollutant], clamped=True)

    for bp_lo, bp_hi, i_lo, i_hi in bands:
        if bp_lo <= concentration <= bp_hi:
            span = bp_hi - bp_lo
            # A degenerate band would divide by zero; fall back to its floor.
            value = (i_lo if span == 0 else
                     (i_hi - i_lo) / span * (concentration - bp_lo) + i_lo)
            return SubIndex(pollutant, concentration, round(value, 2),
                            category_for_index(value), UNITS[pollutant])

    # Concentration fell in a GAP between bands (e.g. PM2.5 = 30.4, which is
    # above the 0-30 band and below the 31-60 band). The CPCB table uses
    # integer edges, so such gaps exist for non-integer data. Interpolate
    # across the gap from the lower band's ceiling to the upper band's floor.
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
    """
    Overall CPCB AQI from a dict of pollutant concentrations.

    Parameters
    ----------
    concentrations : {'pm25': 145.0, 'co': 1.8, ...}. CO in mg/m3, the rest
                     in ug/m3. NaN or missing keys are simply absent.
    check_units    : run the plausibility check (catches mg/ug confusion).
    require_minimum: enforce the CPCB rule of >= 3 pollutants including
                     PM2.5 or PM10. Set False only for diagnostics, never
                     for a published product.

    The minimum-data rule is why PM10 must be modelled in Phase 6 and not
    skipped: without PM2.5 or PM10 there is no valid AQI at all.
    """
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


# =====================================================================
# Vectorised versions, for a whole table or a whole grid
# =====================================================================
def sub_index_array(pollutant: str, values: np.ndarray) -> np.ndarray:
    """
    Vectorised sub-index over an array. NaN in, NaN out.

    Uses np.interp over the breakpoint knots, which reproduces the piecewise
    linear mapping exactly, including across the integer gaps between bands,
    and runs in one pass over a full grid instead of a Python loop.
    """
    if pollutant not in BREAKPOINTS:
        raise KeyError(f"Unknown pollutant '{pollutant}'")
    bands = BREAKPOINTS[pollutant]

    # Build the knot sequence: every band contributes (BP_LO, I_LO) and
    # (BP_HI, I_HI). np.interp then connects them linearly in order.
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
    """
    Vectorised AQI over a DataFrame.

    Parameters
    ----------
    df             : one row per station-day or grid cell-day.
    pollutant_cols : {'pm25': 'pm25_pred', ...} mapping pollutant -> column.
                     Defaults to columns named exactly after the pollutants.
    prefix         : prepended to every output column, e.g. 'pred_'.

    Returns the input frame with these columns added:
        <prefix>aqi, <prefix>aqi_category, <prefix>dominant_pollutant,
        <prefix>n_pollutants, <prefix>aqi_valid,
        <prefix>subindex_<pollutant> for each pollutant present.
    """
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
    stack = np.vstack([sub_matrix[p] for p in names])      # (n_pollutants, n_rows)

    n_valid = np.sum(np.isfinite(stack), axis=0)
    has_pm = np.zeros(len(out), dtype=bool)
    for p in MANDATORY_ONE_OF:
        if p in sub_matrix:
            has_pm |= np.isfinite(sub_matrix[p])

    with np.errstate(invalid="ignore"):
        aqi = np.nanmax(stack, axis=0)
        # nanargmax raises on an all-NaN column, so guard it.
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
    """Human-readable summary of what the engine enforces, for the report."""
    lines = ["CPCB National AQI implementation", "=" * 40,
             f"Aggregation      : maximum of sub-indices",
             f"Minimum data     : >= {MIN_POLLUTANTS_FOR_AQI} pollutants, "
             f"at least one of {MANDATORY_ONE_OF}",
             "Averaging periods:"]
    for p, avg in AVERAGING.items():
        lines.append(f"  {p:<5} {avg:<14} ({UNITS[p]})")
    return "\n".join(lines)
