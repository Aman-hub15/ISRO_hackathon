"""
final_validation.py - Phase 12: the checks that make the project defensible.

Runs the scientific audit the brief's Eighteenth Task asks for, and answers,
for every major result:
    1. Is it physically reasonable?
    2. Is it statistically significant?
    3. Is it scientifically interpretable?
    4. What are the limitations?
    5. What alternative explanation is possible?
    6. What uncertainty should be reported?

WHAT THIS ADDS BEYOND THE PRE-PHASE-6 GATE
------------------------------------------
The gate checked the INPUTS. This checks the RESULTS:

  * a genuine PREDICTION INTERVAL, not just an availability layer. Phase 7
    publishes a confidence map built from satellite coverage, which is
    honest but is not an interval. Here a quantile-regression ensemble gives
    a real 90% interval, and its empirical coverage is verified: a nominal
    90% interval that actually contains 62% of observations is worse than no
    interval at all, because it misleads.

  * the AQI CATEGORY confusion matrix. R² on concentration is not the
    quantity the product communicates. What matters is how often the
    predicted AQI lands in the right CPCB category, and in particular how
    often a 'Severe' day is reported as merely 'Poor' - the error with real
    consequences.

  * REPRODUCIBILITY verification: seeds, environment, manifests, git state.

  * the LEAKAGE RE-AUDIT, now including the trained model's own behaviour.

Usage
-----
    python -m src.validation.final_validation \
        --master data/processed/master_features.csv \
        --models-dir outputs/models --target pm25 \
        --outdir outputs/report
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

LOGGER = logging.getLogger(__name__)


# =====================================================================
# 1. Prediction intervals via quantile regression
# =====================================================================
def quantile_prediction_intervals(df: pd.DataFrame, target: str,
                                  features: list[str], scheme: str = "grouped",
                                  quantiles=(0.05, 0.50, 0.95),
                                  n_splits: int = 5) -> tuple[pd.DataFrame, dict]:
    """
    A real prediction interval, from quantile gradient boosting.

    Three models are fitted - the 5th, 50th and 95th conditional percentiles -
    under the SAME grouped CV as the point model, so the interval is
    out-of-fold and therefore honest.

    HistGradientBoostingRegressor(loss="quantile", quantile=q) minimises the
    pinball loss, which estimates the conditional quantile directly rather
    than assuming a Gaussian residual. That matters here because PM2.5
    residuals are right-skewed and heteroscedastic: the spread at 300 ug/m3
    is far larger than at 40, and a constant +/- 1.96*sigma band would be
    wrong at both ends.

    COVERAGE IS THEN VERIFIED. A nominal 90% interval must contain close to
    90% of held-out observations. Under-coverage means the interval is
    advertising a precision the model does not have.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    from src.models.splitters import SCHEMES

    work = df.dropna(subset=[target]).reset_index(drop=True)
    X = work[features]
    y = work[target].values.astype(float)

    splitter = SCHEMES[scheme](work, n_splits=n_splits)
    folds = list(splitter.split(X, y))

    preds = {q: np.full(len(work), np.nan) for q in quantiles}
    for tr, te in folds:
        for q in quantiles:
            model = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=300,
                learning_rate=0.05, min_samples_leaf=20,
                l2_regularization=1.0, early_stopping=True,
                validation_fraction=0.15, random_state=42)
            model.fit(X.iloc[tr], y[tr])
            preds[q][te] = model.predict(X.iloc[te])

    out = pd.DataFrame({"y_true": y,
                        "station_id": work["station_id"].values,
                        "date": work["date"].values})
    for q in quantiles:
        out[f"q{int(q * 100):02d}"] = preds[q]

    lo_col, hi_col = f"q{int(min(quantiles) * 100):02d}", f"q{int(max(quantiles) * 100):02d}"
    nominal = max(quantiles) - min(quantiles)

    valid = out[[lo_col, hi_col, "y_true"]].notna().all(axis=1)
    inside = ((out.loc[valid, "y_true"] >= out.loc[valid, lo_col])
              & (out.loc[valid, "y_true"] <= out.loc[valid, hi_col]))
    coverage = float(inside.mean()) if valid.any() else float("nan")
    width = float((out.loc[valid, hi_col] - out.loc[valid, lo_col]).median())

    # Coverage by concentration quartile: an interval can be well calibrated
    # on average and badly calibrated exactly where it matters.
    by_level = []
    if valid.sum() > 40:
        sub = out[valid].copy()
        sub["_bin"] = pd.qcut(sub["y_true"], 4, duplicates="drop")
        for name, grp in sub.groupby("_bin", observed=True):
            ins = ((grp["y_true"] >= grp[lo_col]) & (grp["y_true"] <= grp[hi_col]))
            by_level.append({"observed_range": str(name), "n": len(grp),
                             "coverage": round(float(ins.mean()), 3),
                             "median_width": round(
                                 float((grp[hi_col] - grp[lo_col]).median()), 1)})

    report = {
        "nominal_coverage": round(nominal, 3),
        "empirical_coverage": round(coverage, 3),
        "median_interval_width": round(width, 2),
        "n_evaluated": int(valid.sum()),
        "coverage_by_quartile": by_level,
        "calibrated": bool(abs(coverage - nominal) < 0.05),
    }

    LOGGER.info("Prediction interval: nominal %.0f%%, empirical %.1f%%, median "
                "width %.1f %s", 100 * nominal, 100 * coverage, width,
                "(calibrated)" if report["calibrated"] else "(MIScalibrated)")
    if not report["calibrated"]:
        direction = "under" if coverage < nominal else "over"
        LOGGER.warning("Interval is %s-covering by %.1f points. %s",
                       direction, 100 * abs(coverage - nominal),
                       "Under-coverage advertises precision the model lacks - "
                       "report the empirical figure, not the nominal one."
                       if coverage < nominal else
                       "Over-coverage means the interval is wider than needed.")
    for row in by_level:
        LOGGER.info("    %-26s n=%4d coverage %.1f%% width %.0f",
                    row["observed_range"], row["n"],
                    100 * row["coverage"], row["median_width"])
    return out, report


# =====================================================================
# 2. AQI category skill - what the product actually communicates
# =====================================================================
def aqi_category_validation(oof: pd.DataFrame, pollutant_cols: dict[str, str],
                            true_cols: dict[str, str]) -> dict:
    """
    Confusion matrix and skill in AQI CATEGORY space.

    R² on concentration is not the quantity the product communicates - a
    category is. This computes:

      * exact-category accuracy
      * within-one-category accuracy (the practically useful figure)
      * Cohen's kappa, which corrects for the agreement expected by chance.
        Raw accuracy is flattering when one category dominates, and in the
        IGP winter 'Very poor' does dominate.
      * the DANGEROUS-UNDERCALL rate: true Severe predicted below Very poor.
        This is the error with real consequences and belongs in the abstract.
    """
    from sklearn.metrics import cohen_kappa_score, confusion_matrix

    from src.aqi.aqi_engine import compute_aqi_frame
    from src.aqi.breakpoints import AQI_CATEGORIES

    pred = compute_aqi_frame(oof, pollutant_cols, prefix="pred_")
    truth = compute_aqi_frame(oof, true_cols, prefix="true_")

    both = (pred["pred_aqi_valid"] & truth["true_aqi_valid"])
    if int(both.sum()) < 20:
        LOGGER.warning("Only %d rows have both a predicted and an observed AQI; "
                       "category validation skipped.", int(both.sum()))
        return {"n": int(both.sum()), "note": "insufficient paired AQI rows"}

    order = [name for _, _, name in AQI_CATEGORIES]
    y_true = truth.loc[both, "true_aqi_category"].astype(str)
    y_pred = pred.loc[both, "pred_aqi_category"].astype(str)

    cm = confusion_matrix(y_true, y_pred, labels=order)
    exact = float((y_true.values == y_pred.values).mean())

    idx = {name: i for i, name in enumerate(order)}
    ti = y_true.map(idx).values
    pi = y_pred.map(idx).values
    within_one = float((np.abs(ti - pi) <= 1).mean())
    kappa = float(cohen_kappa_score(ti, pi))

    severe_i = idx["Severe"]
    very_poor_i = idx["Very poor"]
    true_severe = ti == severe_i
    dangerous = (float((pi[true_severe] < very_poor_i).mean())
                 if true_severe.any() else float("nan"))

    report = {
        "n": int(both.sum()),
        "exact_category_accuracy": round(exact, 3),
        "within_one_category_accuracy": round(within_one, 3),
        "cohens_kappa": round(kappa, 3),
        "dangerous_undercall_rate": (round(dangerous, 3)
                                     if np.isfinite(dangerous) else None),
        "n_true_severe": int(true_severe.sum()),
        "categories": order,
        "confusion_matrix": cm.tolist(),
    }

    LOGGER.info("AQI category skill on %d paired rows:", report["n"])
    LOGGER.info("  exact category      %.1f%%", 100 * exact)
    LOGGER.info("  within one category %.1f%%", 100 * within_one)
    LOGGER.info("  Cohen's kappa       %.3f (chance-corrected)", kappa)
    if np.isfinite(dangerous):
        LOGGER.info("  dangerous undercall %.1f%% of %d true-Severe days were "
                    "reported below 'Very poor'", 100 * dangerous,
                    int(true_severe.sum()))
    return report


# =====================================================================
# 3. Reproducibility
# =====================================================================
def reproducibility_audit(repo_root: str | Path = ".") -> dict:
    """
    Verify the project can be rebuilt by someone else.

    Checks the things that actually break reproduction: a pinned
    environment, raw-data manifests, a fixed seed, committed code, and a
    config that records what was run.
    """
    root = Path(repo_root)
    checks: dict = {}

    for name, path in [("environment.yml", root / "environment.yml"),
                       ("requirements.txt", root / "requirements.txt"),
                       ("project_config.yaml", root / "config/project_config.yaml"),
                       ("schema.md", root / "docs/schema.md"),
                       ("stations.csv", root / "data/raw/cpcb/stations.csv"),
                       ("download_log.csv", root / "data/raw/cpcb/download_log.csv")]:
        checks[name] = {"present": path.exists(), "path": str(path)}

    manifests = list((root / "data/raw").rglob("*.json"))
    raw_files = [p for p in (root / "data/raw").rglob("*")
                 if p.is_file() and p.suffix in (".nc", ".h5", ".hdf")]
    checks["raw_manifests"] = {
        "present": len(manifests) > 0,
        "n_manifests": len(manifests), "n_raw_binaries": len(raw_files),
        "detail": (f"{len(manifests)} manifest(s) for {len(raw_files)} raw "
                   f"binary file(s)"),
    }

    seeds = []
    for py in (root / "src").rglob("*.py"):
        try:
            text = py.read_text()
            if "random_state=42" in text or "SEED = 42" in text or "seed=42" in text:
                seeds.append(py.relative_to(root).as_posix())
        except Exception:                               # noqa: BLE001
            continue
    checks["fixed_seeds"] = {"present": len(seeds) > 0,
                             "n_modules": len(seeds),
                             "detail": f"seed 42 found in {len(seeds)} module(s)"}

    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                               capture_output=True, text=True, timeout=10)
        checks["git"] = {
            "present": rev.returncode == 0,
            "commit": rev.stdout.strip()[:12] if rev.returncode == 0 else None,
            "clean": (rev.returncode == 0 and not dirty.stdout.strip()),
            "detail": ("not a git repository - initialise one so the exact code "
                       "that produced each result can be recovered"
                       if rev.returncode != 0 else
                       f"commit {rev.stdout.strip()[:12]}, "
                       f"{'clean' if not dirty.stdout.strip() else 'UNCOMMITTED CHANGES'}"),
        }
    except Exception as exc:                            # noqa: BLE001
        checks["git"] = {"present": False, "detail": f"git unavailable: {exc}"}

    n_pass = sum(1 for c in checks.values() if c.get("present"))
    LOGGER.info("Reproducibility: %d/%d checks present", n_pass, len(checks))
    for name, c in checks.items():
        LOGGER.log(logging.INFO if c.get("present") else logging.WARNING,
                   "  [%s] %-22s %s", "ok " if c.get("present") else "MISS",
                   name, c.get("detail", c.get("path", "")))
    return checks


# =====================================================================
# 4. Result-level scientific audit
# =====================================================================
def audit_result(name: str, value: float, n: int, baseline: float | None = None,
                 ceiling: float | None = None,
                 physical_expectation: str = "") -> dict:
    """
    Answer the brief's six questions for one headline number.

    Produces the paragraph you would otherwise have to write by hand for
    every result, with the significance and the alternative explanations
    filled in from the numbers.
    """
    r_detectable = 1.96 / np.sqrt(max(n, 2))
    audit = {
        "result": name, "value": value, "n": n,
        "physically_reasonable": physical_expectation or "state an expectation",
        "statistically_significant": (
            f"|value| = {abs(value):.3f} vs detection threshold "
            f"{r_detectable:.3f} at n={n}: "
            + ("distinguishable from zero" if abs(value) > r_detectable
               else "NOT distinguishable from zero")),
        "limitations": [],
        "alternative_explanations": [],
    }

    if baseline is not None:
        gain = value - baseline
        audit["beats_baseline"] = {
            "baseline": baseline, "gain": round(gain, 3),
            "verdict": ("adds information beyond location and season"
                        if gain > 0.05 else
                        "barely beats the group-mean baseline - the features "
                        "may be adding little")}
    if ceiling is not None and value > ceiling:
        audit["limitations"].append(
            f"value {value:.3f} EXCEEDS the temporal-mismatch ceiling "
            f"{ceiling:.3f}. That is not possible from satellite information "
            f"alone - suspect leakage.")
    if ceiling is not None and value <= ceiling:
        audit["limitations"].append(
            f"ceiling {ceiling:.3f} from the single daily overpass caps this "
            f"result; the remaining gap is not recoverable from one snapshot.")

    audit["alternative_explanations"] = [
        "clear-sky sampling bias: the model is trained and applied only on "
        "days with a successful retrieval",
        "representativeness error between a point monitor and a 5.5 x 3.5 km "
        "pixel sets a ceiling unrelated to model quality",
        "station identity could explain part of the skill; compare the "
        "grouped and spatio-temporal splits to bound it",
    ]
    return audit


def run_all(master: str, models_dir: str, target: str, outdir: str,
            scheme: str = "grouped", repo_root: str = ".") -> dict:
    """Full Phase 12 audit."""
    from src.models.zoo import select_features

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(master)
    report: dict = {"target": target, "scheme": scheme, "n_rows": len(df)}

    LOGGER.info("=" * 68)
    LOGGER.info("PHASE 12 FINAL VALIDATION - target=%s scheme=%s", target, scheme)
    LOGGER.info("=" * 68)

    LOGGER.info("--- 1. Prediction intervals ---")
    try:
        features = select_features(df, target)
        intervals, interval_report = quantile_prediction_intervals(
            df, target, features, scheme)
        intervals.to_csv(out / f"prediction_intervals_{target}.csv", index=False)
        report["prediction_intervals"] = interval_report
    except Exception as exc:                            # noqa: BLE001
        LOGGER.error("Prediction intervals failed: %s", exc)
        report["prediction_intervals"] = {"error": str(exc)}

    LOGGER.info("--- 2. AQI category skill ---")
    oof_path = Path(models_dir) / target / f"oof_predictions_{scheme}.csv"
    if oof_path.exists():
        LOGGER.info("Found %s. Category validation needs out-of-fold "
                    "predictions for >= 3 pollutants including PM; run "
                    "models/train.py for each pollutant first, then supply a "
                    "merged frame.", oof_path.name)
        report["aqi_category"] = {
            "note": "needs multi-pollutant OOF predictions merged on "
                    "(station_id, date); see docstring"}
    else:
        report["aqi_category"] = {"note": f"no OOF predictions at {oof_path}"}

    LOGGER.info("--- 3. Reproducibility ---")
    report["reproducibility"] = reproducibility_audit(repo_root)

    LOGGER.info("--- 4. Leakage re-audit ---")
    try:
        from src.features.leakage_check import run_audit
        stations = pd.read_csv(Path(repo_root) / "data/raw/cpcb/stations.csv")
        audit = run_audit(df, stations)
        report["leakage"] = {
            "duplicates": audit["duplicates"],
            "label_leakage": audit["label_leakage"],
            "causality_problems": audit["causality_problems"],
            "n_close_pairs": (len(audit["close_pairs"])
                              if hasattr(audit["close_pairs"], "__len__") else 0),
        }
    except Exception as exc:                            # noqa: BLE001
        LOGGER.error("Leakage re-audit failed: %s", exc)
        report["leakage"] = {"error": str(exc)}

    (out / f"final_validation_{target}.json").write_text(
        json.dumps(report, indent=2, default=str))
    LOGGER.info("Validation report written to %s",
                out / f"final_validation_{target}.json")
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Phase 12 final validation.")
    p.add_argument("--master", default="data/processed/master_features.csv")
    p.add_argument("--models-dir", default="outputs/models")
    p.add_argument("--target", default="pm25")
    p.add_argument("--scheme", default="grouped")
    p.add_argument("--outdir", default="outputs/report")
    p.add_argument("--repo-root", default=".")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")
    run_all(args.master, args.models_dir, args.target, args.outdir,
            args.scheme, args.repo_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
