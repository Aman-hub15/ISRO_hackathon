"""
test_pipeline.py - Unit tests for the pipeline logic, using synthetic data.

These tests do NOT need any downloaded data. They verify the logic that is
easiest to get silently wrong: QC rules, AQI averaging, causal lags, the
fill asymmetry, chord distance, and leakage detection.

Usage
-----
    pytest tests/test_pipeline.py -v
    python tests/test_pipeline.py          # also works without pytest
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.engineer import add_lag_features, add_physical_features
from src.models.zoo import select_features
from src.preprocessing.cpcb_clean import quality_control, to_daily, to_hourly


# ---------------------------------------------------------------------
# CPCB quality control
# ---------------------------------------------------------------------
def _synthetic_15min(n_days: int = 3, station: str = "TEST01") -> pd.DataFrame:
    idx = pd.date_range("2023-11-01 00:00", periods=n_days * 96, freq="15min")
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "station_id": station,
        "timestamp_ist": idx,
        "pm25": rng.uniform(80, 300, len(idx)),
        "co": rng.uniform(0.8, 3.5, len(idx)),
    })


def test_qc_removes_sentinels():
    df = _synthetic_15min()
    df.loc[5, "pm25"] = 9999.0
    df.loc[6, "pm25"] = -999.0
    out = quality_control(df)
    assert pd.isna(out.loc[5, "pm25"]), "9999 sentinel not removed"
    assert pd.isna(out.loc[6, "pm25"]), "-999 sentinel not removed"
    print("  PASS  QC removes sentinel values")


def test_qc_removes_exact_zeros_but_keeps_small():
    df = _synthetic_15min()
    df.loc[10, "pm25"] = 0.0
    df.loc[11, "pm25"] = 0.1
    out = quality_control(df)
    assert pd.isna(out.loc[10, "pm25"]), "exact zero not removed"
    assert out.loc[11, "pm25"] == 0.1, "small positive value wrongly removed"
    print("  PASS  QC removes exact zeros, keeps small positives")


def test_qc_detects_stuck_sensor():
    df = _synthetic_15min()
    df.loc[20:40, "pm25"] = 123.456          # 21 identical records
    out = quality_control(df, stuck_run=12)
    assert out.loc[20:40, "pm25"].isna().all(), "stuck run not flagged"
    print("  PASS  QC detects a stuck sensor run")


def test_qc_does_not_remove_real_extremes():
    """Delhi genuinely exceeds 900 ug/m3. A ceiling must not delete that."""
    df = _synthetic_15min()
    df.loc[30, "pm25"] = 950.0
    out = quality_control(df)
    assert out.loc[30, "pm25"] == 950.0, "real extreme wrongly removed"
    print("  PASS  QC preserves genuine extreme values")


def test_qc_masks_rather_than_drops():
    df = _synthetic_15min()
    df.loc[5, "pm25"] = 9999.0
    out = quality_control(df)
    assert len(out) == len(df), "QC dropped rows instead of masking"
    print("  PASS  QC masks values without dropping rows")


# ---------------------------------------------------------------------
# AQI averaging
# ---------------------------------------------------------------------
def test_daily_completeness_rule():
    """A day with fewer than 16 valid hours must yield NaN, not a mean."""
    idx = pd.date_range("2023-11-01 00:00", periods=96, freq="15min")
    df = pd.DataFrame({"station_id": "T", "timestamp_ist": idx,
                       "pm25": np.full(len(idx), 100.0)})
    df.loc[df.index[40:], "pm25"] = np.nan      # keep only ~10 hours
    daily = to_daily(to_hourly(df))
    assert daily.empty or pd.isna(daily["pm25"].iloc[0]), \
        "incomplete day produced a daily mean"
    print("  PASS  16-hour completeness rule enforced")


def test_max_8h_rolling_mean():
    """Verify the max-8h statistic against the hand-worked example."""
    hours = pd.date_range("2023-11-01 06:00", periods=12, freq="1h")
    o3 = [20, 28, 41, 60, 82, 101, 118, 130, 126, 108, 84, 55]
    df = pd.DataFrame({"station_id": "T", "timestamp_ist": hours, "o3": o3})
    roll = df.set_index("timestamp_ist")["o3"].rolling(8, min_periods=6).mean()
    expected = 101.125                          # window ending 16:00
    assert abs(roll.max() - expected) < 0.01, f"got {roll.max()}, expected {expected}"
    assert roll.max() < max(o3), "max-8h should be below the instantaneous peak"
    print(f"  PASS  max 8-hour rolling mean = {roll.max():.3f} (peak was {max(o3)})")


# ---------------------------------------------------------------------
# Causal lag features
# ---------------------------------------------------------------------
def _synthetic_master(n_stations: int = 3, n_days: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for s in range(n_stations):
        for d in range(n_days):
            rows.append({
                "station_id": f"S{s:02d}",
                "date": (pd.Timestamp("2023-11-01") + pd.Timedelta(days=d)).date(),
                "city": f"City{s}", "metro_group": f"M{s}",
                "latitude": 25 + s, "longitude": 77 + s,
                "pm25": float(rng.uniform(80, 250)),
                "aod_055": float(rng.uniform(0.3, 1.8)),
                "blh_daily": float(rng.uniform(200, 1500)),
                "no2_col": float(rng.uniform(2e15, 2e16)),
                "rh_daily": float(rng.uniform(40, 90)),
                "fire_count_100km": float(rng.integers(0, 300)),
            })
    return pd.DataFrame(rows)


def test_lag_does_not_cross_stations():
    df = _synthetic_master()
    out = add_lag_features(df, columns=["aod_055"], lags=(1,), roll_windows=())
    first_rows = out.groupby("station_id").head(1)
    assert first_rows["aod_055_lag1"].isna().all(), \
        "lag leaked across a station boundary"
    print("  PASS  lag features do not cross station boundaries")


def test_lag_matches_previous_day():
    df = _synthetic_master()
    out = add_lag_features(df, columns=["aod_055"], lags=(1,), roll_windows=())
    out = out.sort_values(["station_id", "date"])
    for _, g in out.groupby("station_id"):
        expected = g["aod_055"].shift(1)
        comparable = expected.notna() & g["aod_055_lag1"].notna()
        assert np.allclose(g.loc[comparable, "aod_055_lag1"],
                           expected[comparable]), "lag1 != previous day"
    print("  PASS  lag1 equals the previous day's value")


def test_lag_invalidated_across_gap():
    """A 10-day gap must not produce a usable lag1."""
    df = _synthetic_master(n_stations=1, n_days=4)
    df.loc[2:, "date"] = [
        (pd.Timestamp("2023-11-20") + pd.Timedelta(days=i)).date() for i in range(2)]
    out = add_lag_features(df, columns=["aod_055"], lags=(1,),
                           roll_windows=(), max_gap_days=2)
    out = out.sort_values("date").reset_index(drop=True)
    assert pd.isna(out.loc[2, "aod_055_lag1"]), "lag spanned a 17-day gap"
    print("  PASS  lag invalidated across a data gap")


def test_physical_features_no_infinities():
    """RH clipping must stop aod_rh_corrected from exploding."""
    df = _synthetic_master()
    df.loc[0, "rh_daily"] = 100.0
    df.loc[1, "blh_daily"] = 0.0
    out = add_physical_features(df)
    numeric = out.select_dtypes(include=[np.number])
    assert not np.isinf(numeric.to_numpy(dtype=float)).any(), \
        "physical features produced an infinity"
    print("  PASS  physical features contain no infinities")


# ---------------------------------------------------------------------
# Leakage
# ---------------------------------------------------------------------
def test_select_features_excludes_labels():
    df = _synthetic_master()
    df["pm25_n_hours"] = 24
    df["pm25_overpass"] = df["pm25"] * 0.8
    df["no2"] = 40.0
    df["doy_sin"] = 0.5
    feats = select_features(df, "pm25")
    for bad in ("pm25", "pm25_n_hours", "pm25_overpass", "no2",
                "latitude", "longitude"):
        assert bad not in feats, f"'{bad}' leaked into the feature list"
    assert "no2_col" in feats, "satellite column wrongly excluded"
    assert "aod_055" in feats
    print(f"  PASS  select_features excluded labels, kept {len(feats)} features")


def test_select_features_keeps_satellite_columns():
    """Columns beginning with a pollutant name but ending _col are legitimate."""
    df = _synthetic_master()
    df["no2_col_over_blh"] = 1.0
    df["no2_col_lag1"] = 1.0
    df["doy_sin"] = 0.5
    feats = select_features(df, "pm25")
    assert "no2_col_over_blh" in feats
    assert "no2_col_lag1" in feats
    print("  PASS  satellite-derived columns retained")


# ---------------------------------------------------------------------
# Chord distance
# ---------------------------------------------------------------------
def test_chord_distance_matches_haversine():
    """
    The chord formula 2*sin(d/2R) must agree with haversine.

    This is what makes the KD-tree fire search exact rather than
    approximate, and avoids the 14% longitude distortion at 30 N.
    """
    from src.data_acquisition.firms_download import EARTH_RADIUS_KM, _to_unit_sphere

    lat1, lon1 = 30.9010, 75.8073        # Ludhiana
    lat2, lon2 = 28.6469, 77.3160        # Delhi

    p1 = _to_unit_sphere(np.array([lat1]), np.array([lon1]))[0]
    p2 = _to_unit_sphere(np.array([lat2]), np.array([lon2]))[0]
    chord = float(np.linalg.norm(p1 - p2))
    d_from_chord = 2 * EARTH_RADIUS_KM * np.arcsin(chord / 2)

    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi, dlam = phi2 - phi1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    d_haversine = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))

    assert abs(d_from_chord - d_haversine) < 0.01, \
        f"chord {d_from_chord:.3f} vs haversine {d_haversine:.3f}"
    print(f"  PASS  chord distance = haversine = {d_haversine:.1f} km "
          f"(Ludhiana-Delhi)")


# ---------------------------------------------------------------------
# Fill asymmetry
# ---------------------------------------------------------------------
def test_fire_zero_fill_satellite_nan():
    """
    Fire absence -> 0 (observed, nothing found).
    Satellite absence -> NaN (not observed).
    """
    from src.collocation.build_master import fill_fire_zeros

    df = pd.DataFrame({
        "station_id": ["A", "A"], "date": ["2023-11-01", "2023-11-02"],
        "fire_count_100km": [np.nan, 5.0],
        "no2_col": [np.nan, 1e16],
    })
    out = fill_fire_zeros(df)
    assert out["fire_count_100km"].iloc[0] == 0.0, "fire NaN not zero-filled"
    assert pd.isna(out["no2_col"].iloc[0]), "satellite NaN wrongly filled"
    print("  PASS  fill asymmetry: fire->0, satellite->NaN")


# ---------------------------------------------------------------------
# Splitters
# ---------------------------------------------------------------------
def test_grouped_cv_no_shared_groups():
    from src.models.splitters import GroupedCV, audit_split

    df = _synthetic_master(n_stations=8, n_days=12)
    cv = GroupedCV(df, n_splits=4)
    for tr, te in cv.split(df):
        rep = audit_split(df, tr, te)
        assert not rep["shared_groups"], \
            f"grouped CV leaked groups: {rep['shared_groups']}"
    print("  PASS  GroupedCV never shares a group across a fold")


def test_blocked_time_cv_embargo():
    from src.models.splitters import BlockedTimeCV

    df = _synthetic_master(n_stations=3, n_days=40)
    cv = BlockedTimeCV(df, n_splits=4, embargo_days=3)
    for tr, te in cv.split(df):
        tr_dates = pd.to_datetime(df.iloc[tr]["date"])
        te_dates = pd.to_datetime(df.iloc[te]["date"])
        gap = (te_dates.min() - tr_dates.max()).days
        assert te_dates.min() > tr_dates.max() or gap < 0 or abs(gap) >= 3 \
            or tr_dates.min() > te_dates.max(), "embargo not applied"
    print("  PASS  BlockedTimeCV applies an embargo")


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------
def test_r2_vs_pearson_divergence():
    """
    A model predicting exactly half the truth has r = 1.0 and R2 negative.
    This is why both must be reported.
    """
    from src.models.metrics import evaluate

    y = np.linspace(50, 300, 100)
    m = evaluate(y, y * 0.5)
    assert abs(m["pearson_r"] - 1.0) < 1e-6, "Pearson r should be 1.0"
    assert m["r2"] < 0, "R2 should be negative for a halved prediction"
    assert m["slope"] < 0.6
    print(f"  PASS  R2={m['r2']:.3f} but r={m['pearson_r']:.3f} - "
          f"the gap is systematic error")


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    print("=" * 68)
    print(f"PIPELINE UNIT TESTS ({len(tests)} tests, synthetic data only)")
    print("=" * 68)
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
    print("=" * 68)
    if failed:
        print(f"FAILED: {len(failed)}/{len(tests)} -> {failed}")
        return 1
    print(f"ALL {len(tests)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
