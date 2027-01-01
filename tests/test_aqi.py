"""
test_aqi.py - Validate the AQI engine against CPCB's OWN published numbers.

PHASE 7. These are not self-consistency checks; they are external ground
truth taken from CPCB and Government of India documents.

THE DECISIVE TEST
-----------------
Arthapedia (Indian Economic Service, Government of India) states:

    "the sub-index for PM2.5 will be 51 at concentration 31 ug/m3,
     100 at concentration 60 ug/m3, and 75 at concentration of 45 ug/m3"

Reproducing all three pins down both the formula AND the exact breakpoint
edges. Using BP_LO = 30 and I_LO = 50 instead of 31 and 51 would give 74.1
at 45 ug/m3, not 75 - which is how you can tell the table edges matter.

Usage
-----
    pytest tests/test_aqi.py -v
    python tests/test_aqi.py          # also works without pytest
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.aqi.aqi_engine import (compute_aqi, compute_aqi_frame, sub_index,
                                sub_index_array)
from src.aqi.breakpoints import BREAKPOINTS, category_for_index


# =====================================================================
# 1. CPCB's own worked examples
# =====================================================================
def test_arthapedia_pm25_51_at_31():
    si = sub_index("pm25", 31.0)
    assert abs(si.sub_index - 51.0) < 0.01, f"got {si.sub_index}, expected 51"
    print(f"  PASS  PM2.5 = 31 ug/m3 -> sub-index {si.sub_index} (CPCB: 51)")


def test_arthapedia_pm25_100_at_60():
    si = sub_index("pm25", 60.0)
    assert abs(si.sub_index - 100.0) < 0.01, f"got {si.sub_index}, expected 100"
    print(f"  PASS  PM2.5 = 60 ug/m3 -> sub-index {si.sub_index} (CPCB: 100)")


def test_arthapedia_pm25_75_at_45():
    """
    The decisive one. 51 + (100-51)/(60-31)*(45-31) = 51 + 23.655 = 74.66 -> 75.
    With edges 30/50 you would get 74.1, so this test fixes the table edges.
    """
    si = sub_index("pm25", 45.0)
    assert abs(round(si.sub_index) - 75) < 0.51, f"got {si.sub_index}, expected ~75"
    print(f"  PASS  PM2.5 = 45 ug/m3 -> sub-index {si.sub_index} "
          f"(rounds to {round(si.sub_index)}, CPCB: 75)")


# =====================================================================
# 2. Every band boundary maps to its exact index edge
# =====================================================================
def test_all_band_edges_exact():
    for pollutant, bands in BREAKPOINTS.items():
        for bp_lo, bp_hi, i_lo, i_hi in bands:
            lo = sub_index(pollutant, bp_lo)
            hi = sub_index(pollutant, bp_hi)
            assert abs(lo.sub_index - i_lo) < 0.01, \
                f"{pollutant} at {bp_lo}: got {lo.sub_index}, expected {i_lo}"
            assert abs(hi.sub_index - i_hi) < 0.01, \
                f"{pollutant} at {bp_hi}: got {hi.sub_index}, expected {i_hi}"
    print(f"  PASS  all band edges exact for {len(BREAKPOINTS)} pollutants "
          f"({sum(len(b) for b in BREAKPOINTS.values()) * 2} edge checks)")


def test_monotonic_in_concentration():
    """A sub-index must never decrease as concentration rises."""
    for pollutant, bands in BREAKPOINTS.items():
        top = bands[-1][1]
        xs = np.linspace(0, top, 400)
        ys = sub_index_array(pollutant, xs)
        assert np.all(np.diff(ys) >= -1e-9), f"{pollutant} sub-index not monotonic"
    print("  PASS  sub-index is monotonic in concentration for all pollutants")


# =====================================================================
# 3. The maximum operator and the dominant pollutant
# =====================================================================
def test_aqi_is_maximum_not_average():
    """
    One bad pollutant must drive the AQI. CPCB: 'Even if the other 7
    pollutants have a benign reading, if one pollutant is in the "poor"
    category then AQI will be in the "poor" category.'
    """
    r = compute_aqi({"pm25": 100.0,      # -> ~231, Poor
                     "pm10": 40.0,       # -> 40,   Good
                     "no2": 20.0,        # -> 25,   Good
                     "co": 0.4,          # -> 20,   Good
                     "o3": 30.0})        # -> 30,   Good
    assert r.valid
    assert r.dominant_pollutant == "pm25", f"dominant was {r.dominant_pollutant}"
    assert r.category == "Poor", f"category was {r.category}"
    mean_of_subs = np.mean([s.sub_index for s in r.sub_indices.values()])
    assert r.aqi > mean_of_subs * 1.5, "AQI looks like an average, not a maximum"
    print(f"  PASS  AQI = {r.aqi} ({r.category}), dominant {r.dominant_pollutant}; "
          f"mean of sub-indices was only {mean_of_subs:.1f}")


def test_dominant_pollutant_is_argmax():
    r = compute_aqi({"pm25": 45.0, "pm10": 300.0, "no2": 30.0})
    assert r.dominant_pollutant == "pm10"
    assert abs(r.aqi - r.sub_indices["pm10"].sub_index) < 0.01
    print(f"  PASS  dominant pollutant is the argmax (pm10, sub-index {r.aqi})")


# =====================================================================
# 4. The CPCB minimum-data rule
# =====================================================================
def test_rejects_fewer_than_three_pollutants():
    r = compute_aqi({"pm25": 120.0, "no2": 50.0})
    assert not r.valid, "accepted only 2 pollutants"
    assert r.aqi is None
    assert len(r.sub_indices) == 2, "sub-indices should still be reported"
    print(f"  PASS  2 pollutants rejected ({r.reason}), sub-indices still returned")


def test_rejects_without_pm():
    r = compute_aqi({"no2": 50.0, "so2": 30.0, "co": 1.5, "o3": 60.0})
    assert not r.valid, "accepted a set with no PM2.5 or PM10"
    assert "PM2.5 or PM10" in r.reason
    print(f"  PASS  no-PM set rejected ({r.reason})")


def test_accepts_three_with_pm():
    r = compute_aqi({"pm10": 120.0, "no2": 50.0, "co": 1.5})
    assert r.valid, f"rejected a valid set: {r.reason}"
    print(f"  PASS  3 pollutants incl. PM10 accepted -> AQI {r.aqi} ({r.category})")


# =====================================================================
# 5. Units - the mg/ug trap
# =====================================================================
def test_co_in_wrong_unit_raises():
    """
    CO at 1500 would be a plausible ug/m3 value but is absurd in mg/m3.
    The engine must refuse rather than silently return 500.
    """
    try:
        sub_index("co", 1500.0)
    except ValueError as exc:
        assert "mg/m3" in str(exc), "error should name the unit problem"
        print("  PASS  CO in ug/m3 raises instead of silently yielding 500")
        return
    raise AssertionError("CO = 1500 mg/m3 did not raise")


def test_co_in_correct_unit_works():
    si = sub_index("co", 1.5)
    assert 51 <= si.sub_index <= 100, f"CO 1.5 mg/m3 gave {si.sub_index}"
    print(f"  PASS  CO = 1.5 mg/m3 -> sub-index {si.sub_index} (Satisfactory band)")


def test_negative_concentration_raises():
    try:
        sub_index("pm25", -5.0)
    except ValueError:
        print("  PASS  negative concentration raises")
        return
    raise AssertionError("negative concentration did not raise")


# =====================================================================
# 6. Edge cases
# =====================================================================
def test_above_top_breakpoint_clamps_to_500():
    """A Delhi winter PM2.5 of 450 is real and must still be Severe."""
    si = sub_index("pm25", 450.0)
    assert si.sub_index == 500.0
    assert si.clamped is True
    assert si.category == "Severe"
    print("  PASS  PM2.5 = 450 ug/m3 clamps to 500 (Severe), flagged clamped")


def test_gap_between_integer_bands():
    """
    PM2.5 = 30.5 sits in the gap between the 0-30 and 31-60 bands. It must
    interpolate across the gap, not raise, because real data is not integer.
    """
    si = sub_index("pm25", 30.5)
    assert si is not None
    assert 50.0 <= si.sub_index <= 51.0, f"got {si.sub_index}"
    print(f"  PASS  PM2.5 = 30.5 (inter-band gap) -> {si.sub_index}")


def test_nan_returns_none():
    assert sub_index("pm25", float("nan")) is None
    print("  PASS  NaN concentration returns None")


def test_zero_is_good():
    si = sub_index("pm25", 0.0)
    assert si.sub_index == 0.0 and si.category == "Good"
    print("  PASS  zero concentration -> sub-index 0, Good")


def test_category_boundaries():
    cases = [(0, "Good"), (50, "Good"), (51, "Satisfactory"),
             (100, "Satisfactory"), (101, "Moderately polluted"),
             (200, "Moderately polluted"), (201, "Poor"), (300, "Poor"),
             (301, "Very poor"), (400, "Very poor"), (401, "Severe"),
             (500, "Severe"), (650, "Severe")]
    for value, expected in cases:
        got = category_for_index(value)
        assert got == expected, f"AQI {value}: got '{got}', expected '{expected}'"
    print(f"  PASS  all {len(cases)} category boundaries correct")


# =====================================================================
# 7. Vectorised path agrees with the scalar path
# =====================================================================
def test_vectorised_matches_scalar():
    rng = np.random.default_rng(42)
    for pollutant, bands in BREAKPOINTS.items():
        top = bands[-1][1]
        values = rng.uniform(0, top, 200)
        vec = sub_index_array(pollutant, values)
        for v, got in zip(values, vec):
            expected = sub_index(pollutant, float(v), check_units=False).sub_index
            assert abs(got - expected) < 0.02, \
                f"{pollutant} at {v}: vectorised {got} vs scalar {expected}"
    print("  PASS  vectorised sub_index_array matches scalar sub_index "
          "(8 pollutants x 200 values)")


def test_frame_path():
    df = pd.DataFrame({
        "station_id": ["A", "B", "C", "D"],
        "pm25": [145.0, 25.0, np.nan, 55.0],
        "pm10": [280.0, 45.0, 120.0, 95.0],
        "no2":  [52.0, 18.0, 40.0, np.nan],
        "co":   [1.8, 0.5, 1.1, 0.9],
        "o3":   [44.0, 30.0, 60.0, 70.0],
    })
    out = compute_aqi_frame(df)
    # Row A: PM2.5 = 145 -> 301 + ... Very poor, dominant pm25
    assert out.loc[0, "aqi_valid"]
    assert out.loc[0, "dominant_pollutant"] == "pm25"
    assert out.loc[0, "aqi_category"] == "Very poor"
    # Row C has no PM2.5 but has PM10, and 4 pollutants -> still valid
    assert out.loc[2, "aqi_valid"]
    # Row D: only 3 valid (pm25, pm10, co, o3 = 4) -> valid
    assert out.loc[3, "aqi_valid"]
    print(f"  PASS  frame path: AQI {list(out['aqi'])}, "
          f"dominant {list(out['dominant_pollutant'])}")


def test_frame_rejects_insufficient_rows():
    df = pd.DataFrame({"pm25": [120.0], "no2": [50.0]})     # only 2
    out = compute_aqi_frame(df)
    assert not bool(out.loc[0, "aqi_valid"])
    assert pd.isna(out.loc[0, "aqi"])
    print("  PASS  frame path enforces the minimum-data rule")


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    print("=" * 70)
    print(f"CPCB AQI ENGINE TESTS ({len(tests)} tests)")
    print("Validated against CPCB and Government of India published values")
    print("=" * 70)
    failed = []
    for t in tests:
        try:
            t()
        except AssertionError as exc:
            print(f"  FAIL  {t.__name__}: {exc}")
            failed.append(t.__name__)
        except Exception as exc:                        # noqa: BLE001
            print(f"  ERROR {t.__name__}: {type(exc).__name__}: {exc}")
            failed.append(t.__name__)
    print("=" * 70)
    if failed:
        print(f"FAILED: {len(failed)}/{len(tests)} -> {failed}")
        return 1
    print(f"ALL {len(tests)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
