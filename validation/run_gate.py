"""
run_gate.py - Automated pre-Phase-6 validation gate.

Runs every mechanical check in Gates 1-4 and prints a pass/fail summary.
Checks requiring human judgement (visual coordinate verification, hand
calculations) are listed as manual items.

GATE 4 is SKIPPED at tier 0, because scientific validity is not evaluable
on seven days: the boundary-layer trapping mechanism is a December-January
phenomenon, and at n~170 the detection threshold for a correlation is
|r| ~ 0.15.

Usage
-----
    python -m src.validation.run_gate \
        --master data/processed/master_features.csv \
        --stations data/raw/cpcb/stations.csv \
        --config config/project_config.yaml \
        --tier 0

Exit code 0 = GATE OPEN.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

LOGGER = logging.getLogger(__name__)

EXPECTED_ROWS = {0: (50, 400), 1: (800, 6000), 2: (8000, 60000)}

# A missing REQUIRED column is a hard failure. Silently skipping it is how a
# dead data source stays invisible until it surfaces as a mysterious n=0
# correlation two gates later.
REQUIRED_RAW = ["pm25", "no2_col", "aod_055", "blh_daily", "t2m_daily"]
REQUIRED_ENGINEERED = ["doy_sin", "aod_over_blh", "log_blh"]

UNIT_CHECKS = {
    "pm25": (30, 400), "co": (0.2, 10), "no2": (5, 200),
    "no2_col": (1e14, 1e17), "aod_055": (0.0, 5.0),
    "blh_daily": (50, 3000), "t2m_daily": (270, 320), "rh_daily": (0, 100),
}


class Gate:
    """Collects check results and renders a summary."""

    def __init__(self) -> None:
        self.results: list[dict] = []

    def check(self, gate: str, name: str, passed: bool, detail: str = "",
              blocking: bool = True) -> bool:
        self.results.append({"gate": gate, "check": name, "passed": bool(passed),
                             "blocking": blocking, "detail": detail})
        level = (logging.INFO if passed
                 else (logging.ERROR if blocking else logging.WARNING))
        LOGGER.log(level, "[%s] %-44s %s  %s", gate, name,
                   "PASS" if passed else ("FAIL" if blocking else "WARN"), detail)
        return passed

    def summary(self) -> tuple[pd.DataFrame, bool]:
        df = pd.DataFrame(self.results)
        blocking_failures = df[(~df["passed"]) & (df["blocking"])]
        warnings = df[(~df["passed"]) & (~df["blocking"])]
        print("\n" + "=" * 72)
        print(f"GATE SUMMARY: {int(df['passed'].sum())}/{len(df)} checks passed")
        print(f"  blocking failures: {len(blocking_failures)}")
        print(f"  warnings:          {len(warnings)}")
        print("=" * 72)
        if len(blocking_failures):
            print("\nBLOCKING FAILURES - fix before Phase 6:")
            for _, r in blocking_failures.iterrows():
                print(f"  [{r['gate']}] {r['check']}: {r['detail']}")
        if len(warnings):
            print("\nWARNINGS - investigate, may proceed:")
            for _, r in warnings.iterrows():
                print(f"  [{r['gate']}] {r['check']}: {r['detail']}")
        ok = len(blocking_failures) == 0
        print("\n" + ("GATE OPEN - proceed to Phase 6." if ok
                      else "GATE CLOSED - do not train models yet."))
        return df, ok


def _assert_engineered(df: pd.DataFrame, path: str) -> None:
    """
    Refuse to gate an un-engineered table.

    Gate 4 tests engineered features. Running it on build_master's output
    produces 'n=0' failures that look like data problems but are FILE
    problems. Fail loudly and name the fix.
    """
    markers = REQUIRED_ENGINEERED
    absent = [m for m in markers if m not in df.columns]
    if len(absent) == len(markers):
        raise SystemExit(
            f"\nFATAL: '{path}' has none of {markers}.\n"
            f"This looks like build_master.py output, not engineer_all output.\n"
            f"Run:  python -m src.features.engineer "
            f"--master {path} --out data/processed/master_features.csv\n"
            f"then re-run the gate with "
            f"--master data/processed/master_features.csv\n")
    if absent:
        LOGGER.error("Partially engineered table - missing %s", absent)


def _safe_corr(df: pd.DataFrame, x: str, y: str,
               min_n: int = 50) -> tuple[float, int, str]:
    """
    Pearson r, sample size, and an EXPLICIT reason when it cannot be computed.

    Returning n=0 for both 'column absent' and 'no overlapping rows' hides
    the distinction that matters most, which is exactly the ambiguity that
    cost a debugging session earlier in this project.
    """
    missing = [c for c in (x, y) if c not in df.columns]
    if missing:
        return np.nan, 0, f"column absent: {missing}"

    pair = df[[x, y]].apply(pd.to_numeric, errors="coerce")
    n_inf = int(np.isinf(pair.to_numpy(dtype=float)).sum())
    sub = pair.replace([np.inf, -np.inf], np.nan).dropna()

    if len(sub) == 0:
        nx, ny = int(pair[x].notna().sum()), int(pair[y].notna().sum())
        return np.nan, 0, (f"no overlapping rows ({x}: {nx} non-null, "
                           f"{y}: {ny} non-null)")
    if len(sub) < min_n:
        return np.nan, len(sub), f"only {len(sub)} paired rows (need {min_n})"
    if sub[x].nunique() < 2 or sub[y].nunique() < 2:
        return np.nan, len(sub), "a column is constant"

    r = float(stats.pearsonr(sub[x], sub[y])[0])
    note = f"{n_inf} infinities dropped" if n_inf else ""
    return r, len(sub), note


def run_gate(master_path: str, stations_path: str, config_path: str,
             tier: int = 1) -> bool:
    g = Gate()

    # ---------------- GATE 1: configuration ----------------
    cfg_ok = Path(config_path).exists()
    g.check("G1", "config file exists", cfg_ok, config_path)
    if cfg_ok:
        try:
            cfg = yaml.safe_load(Path(config_path).read_text())
            g.check("G1", "config parses", True, f"{len(cfg)} top-level keys")
            g.check("G1", "random seed defined",
                    "modelling" in cfg and "random_seed" in cfg.get("modelling", {}),
                    str(cfg.get("modelling", {}).get("random_seed")))
        except Exception as exc:                        # noqa: BLE001
            g.check("G1", "config parses", False, str(exc))

    stations = pd.read_csv(stations_path)
    g.check("G1", "stations: unique ids", bool(stations["station_id"].is_unique),
            f"n={len(stations)}")
    g.check("G1", "stations: coords in India",
            bool(stations["latitude"].between(6, 38).all()
                 and stations["longitude"].between(68, 98).all()))
    group_col = "metro_group" if "metro_group" in stations.columns else "city"
    n_groups = int(stations[group_col].nunique())
    g.check("G1", f"stations: >=8 groups ({group_col})", n_groups >= 8,
            f"n_groups={n_groups}", blocking=(tier >= 1))
    largest = int(stations[group_col].value_counts().max())
    g.check("G1", "stations: no group dominates", largest <= 6,
            f"largest group has {largest}", blocking=False)

    # ---------------- GATE 3: master table ----------------
    df = pd.read_csv(master_path)
    _assert_engineered(df, master_path)

    g.check("G3", "master table loads", True, f"{len(df)} rows, {df.shape[1]} cols")
    lo, hi = EXPECTED_ROWS.get(tier, (1, 10 ** 9))
    g.check("G3", f"row count in tier-{tier} range", lo <= len(df) <= hi,
            f"n={len(df)}, expected {lo}-{hi}")

    min_stations = 3 if tier == 0 else 20
    g.check("G3", f"stations retained >= {min_stations}",
            df["station_id"].nunique() >= min_stations,
            f"n={df['station_id'].nunique()}")
    n_dup = int(df.duplicated(["station_id", "date"]).sum())
    g.check("G3", "no duplicate station-days", n_dup == 0, f"{n_dup} duplicates")

    unmatched = (set(df["station_id"].astype(str))
                 - set(stations["station_id"].astype(str)))
    g.check("G3", "all station ids known to stations.csv", not unmatched,
            str(sorted(unmatched)[:5]))

    numeric = df.select_dtypes(include=[np.number])
    n_inf = int(np.isinf(numeric.to_numpy(dtype=float)).sum())
    g.check("G3", "no infinities", n_inf == 0, f"{n_inf} infinite values")

    for col in REQUIRED_RAW:
        present = col in df.columns
        g.check("G3", f"required column '{col}' exists", present,
                "" if present else "COLUMN ABSENT - upstream source produced nothing")

    for col in REQUIRED_ENGINEERED:
        present = col in df.columns
        n = int(df[col].notna().sum()) if present else 0
        g.check("G3", f"engineered column '{col}'", present and n > 0,
                "OK" if present and n > 0 else
                ("ABSENT - was engineer_all() run on this file?" if not present
                 else "present but entirely null - check source column overlap"))

    # Only the BASE fire columns must be zero-filled. Their *_lag1/*_lag2/
    # *_roll3 derivatives are legitimately NaN at the start of each station's
    # series, and flagging those would be a false positive.
    base_fire = [c for c in df.columns
                 if c.startswith(("fire_count_", "fire_frp_"))
                 and not any(s in c for s in ("_lag", "_roll"))]
    if base_fire:
        n_fire_nan = int(df[base_fire].isna().sum().sum())
        g.check("G3", "base fire columns zero-filled", n_fire_nan == 0,
                f"{n_fire_nan} NaN across {len(base_fire)} base fire columns")

    for c in [c for c in ("no2_col", "hcho_col", "co_col", "aod_055") if c in df.columns]:
        pct = 100 * float(df[c].notna().mean())
        g.check("G3", f"{c} availability >= 25%", pct >= 25, f"{pct:.1f}%",
                blocking=(c in ("no2_col", "aod_055") and tier >= 1))

    if "blh_daily" in df.columns:
        pct = 100 * float(df["blh_daily"].notna().mean())
        g.check("G3", "ERA5 join near-complete", pct >= 95,
                f"blh_daily {pct:.1f}% present (ERA5 has no gaps; "
                f"anything missing is a join failure)")

    # ---------------- GATE 2: unit sanity ----------------
    for col, (lo_u, hi_u) in UNIT_CHECKS.items():
        if col not in df.columns:
            continue
        med = df[col].median()
        g.check("G2", f"{col} median plausible",
                bool(pd.notna(med) and lo_u <= med <= hi_u),
                f"median={med:.4g} expected {lo_u}-{hi_u}")

    if {"pm25", "pm10"} <= set(df.columns):
        sub = df[["pm25", "pm10"]].dropna()
        frac = float((sub["pm25"] > sub["pm10"]).mean()) if len(sub) else 0.0
        g.check("G2", "PM2.5 <= PM10", frac < 0.02, f"{frac:.1%} violations")

    if "hcho_col" in df.columns:
        median_px = (df["hcho_col_count"].median()
                     if "hcho_col_count" in df.columns else np.nan)
        n_neg = int((df["hcho_col"] < 0).sum())
        if pd.notna(median_px) and median_px >= 10:
            g.check("G2", "HCHO negatives (informational)", True,
                    f"{n_neg} negatives; spatial averaging over ~{median_px:.0f} px "
                    f"removes them by construction - expected", blocking=False)
        else:
            g.check("G2", "HCHO negatives retained", n_neg > 0,
                    f"{n_neg} negatives with only ~{median_px} px per sample; "
                    f"absence here would suggest clipping", blocking=False)

    # ---------------- GATE 4: scientific validity ----------------
    if tier >= 1:
        r_aod, n_aod, why_aod = _safe_corr(df, "aod_055", "pm25")
        r_ratio, n_ratio, why_ratio = _safe_corr(df, "aod_over_blh", "pm25")
        g.check("G4", "aod_over_blh vs pm25 >= 0.45",
                bool(pd.notna(r_ratio) and r_ratio >= 0.45),
                f"r={r_ratio:.3f} n={n_ratio} {why_ratio}"
                if pd.notna(r_ratio) else f"n={n_ratio} {why_ratio}")
        if pd.notna(r_aod) and pd.notna(r_ratio):
            g.check("G4", "BLH improves on raw AOD by >= 0.08",
                    (r_ratio - r_aod) >= 0.08,
                    f"raw={r_aod:.3f} ratio={r_ratio:.3f} gain={r_ratio - r_aod:+.3f}")

        r_no2, n_no2, why_no2 = _safe_corr(df, "no2_col", "no2")
        g.check("G4", "no2_col vs no2 >= 0.35",
                bool(pd.notna(r_no2) and r_no2 >= 0.35),
                f"r={r_no2:.3f} n={n_no2} {why_no2}"
                if pd.notna(r_no2) else f"n={n_no2} {why_no2}")

        r_blh, n_blh, why_blh = _safe_corr(df, "blh_daily", "pm25")
        g.check("G4", "blh vs pm25 negative",
                bool(pd.notna(r_blh) and r_blh <= -0.25),
                f"r={r_blh:.3f} n={n_blh} {why_blh}"
                if pd.notna(r_blh) else f"n={n_blh} {why_blh}")
    else:
        print("\nGATE 4 skipped at tier 0: scientific validity is not evaluable on "
              "seven days.\nThe boundary-layer mechanism is a Dec-Jan phenomenon and "
              "the detection\nthreshold at n~170 is |r| ~ 0.15. Re-run at tier 1.")

    # Numbers to record regardless of tier
    if "pm25" in df.columns:
        work = df.dropna(subset=["pm25"]).copy()
        work["month"] = pd.to_datetime(work["date"]).dt.month
        total_ss = float(((work["pm25"] - work["pm25"].mean()) ** 2).sum())
        if total_ss > 0:
            resid = (work["pm25"]
                     - work.groupby(["station_id", "month"])["pm25"].transform("mean"))
            r2_group = 1 - float((resid ** 2).sum()) / total_ss
            g.check("G4", "group-mean baseline recorded", True,
                    f"station x month R2 = {r2_group:.3f}  <-- Phase 6 must BEAT this")

    if {"pm25", "pm25_overpass"} <= set(df.columns):
        r_t, n_t, why_t = _safe_corr(df, "pm25", "pm25_overpass")
        g.check("G4", "temporal ceiling recorded", pd.notna(r_t),
                f"r={r_t:.3f}  R2 ceiling = {r_t ** 2:.3f}  "
                f"<-- Phase 6 must NOT EXCEED this"
                if pd.notna(r_t) else f"n={n_t} {why_t}")
    else:
        g.check("G4", "temporal ceiling computed", False,
                "pm25_overpass absent; add overpass_window_daily() in cpcb_clean "
                "and rebuild", blocking=False)

    # ---------------- Manual items ----------------
    print("\n" + "-" * 72)
    print("MANUAL CHECKS - confirm these yourself; they cannot be automated:")
    for item in [
        "All station coordinates plotted on a map and visually correct",
        "One CPCB station-day daily mean verified by hand in a spreadsheet",
        "One ERA5 BLH value verified against the raw NetCDF",
        "One fire_count_100km verified by manual chord-distance calculation",
        "GEE L3 vs local L2 mean agree within +/-15% for one day",
        "A night-overpass fire detection carries the NEXT IST date",
        "No fire detections at known refinery or flare coordinates",
        "download_log.csv covers every downloaded file with no date gaps",
        "environment.yml exported and committed",
        "All code committed; data/ is git-ignored",
    ]:
        print(f"  [ ] {item}")
    print("-" * 72)

    _, ok = g.summary()
    return ok


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Pre-Phase-6 validation gate.")
    p.add_argument("--master", default="data/processed/master_features.csv")
    p.add_argument("--stations", default="data/raw/cpcb/stations.csv")
    p.add_argument("--config", default="config/project_config.yaml")
    p.add_argument("--tier", type=int, default=1, choices=[0, 1, 2])
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(levelname)-8s | %(message)s")
    return 0 if run_gate(args.master, args.stations, args.config, args.tier) else 1


if __name__ == "__main__":
    sys.exit(main())
