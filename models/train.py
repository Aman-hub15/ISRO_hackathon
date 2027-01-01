"""
train.py - Cross-validated model comparison for one pollutant.

PHASE 6. Runs every baseline and every model under one CV scheme, pools the
out-of-fold predictions, and writes a comparison table plus stratified
breakdowns.

Input  : data/processed/master_features.csv  (engineer.py output)
Output : outputs/models/<target>/comparison_<scheme>.csv
         outputs/models/<target>/oof_predictions_<scheme>.csv
         outputs/models/<target>/by_station_<scheme>.csv
         outputs/models/<target>/by_month_<scheme>.csv
         outputs/models/<target>/by_concentration_<scheme>.csv
         outputs/models/<target>/best_model_<scheme>.joblib

Usage
-----
    python -m src.models.train --target pm25 --scheme grouped --log-target
    python -m src.models.train --target pm25 --scheme temporal --log-target
    python -m src.models.train --target pm25 --scheme spatiotemporal --log-target

The GROUPED number is your headline; the SPATIOTEMPORAL number is your
conservative claim. Report both.

Expected out-of-fold R2 by target
---------------------------------
    pm25  0.55-0.75   aod_over_blh is the primary predictor
    pm10  0.45-0.65   coarse mode is less AOD-correlated
    no2   0.45-0.65   steep urban gradients hurt
    co    0.35-0.55   column is free-troposphere-weighted
    o3    0.40-0.60   NO satellite predictor; t2m/ssrd/NO2/HCHO only
    so2   0.15-0.35   retrieval noise dominates; report honestly
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.models.baselines import BASELINES
from src.models.metrics import (comparison_table, evaluate, evaluate_by_concentration,
                                evaluate_stratified)
from src.models.splitters import (SCHEMES, audit_split, resolve_group_column,
                                  temporal_holdout)
from src.models.zoo import build_models, select_features

LOGGER = logging.getLogger(__name__)

SATELLITE_COLS = ("no2_col", "hcho_col", "co_col", "aod_055")


def add_missingness_indicators(df: pd.DataFrame, columns) -> pd.DataFrame:
    """
    Add binary indicators for satellite availability.

    Phase 5 established that satellite missingness is INFORMATIVE: data is
    more available on clear, stagnant, polluted days. The indicator is also
    available at inference time over a grid, so using it is legitimate
    rather than leakage.
    """
    out = df.copy()
    for c in [c for c in columns if c in out.columns]:
        out[f"{c}_is_missing"] = out[c].isna().astype(int)
    return out


def run_cv(df: pd.DataFrame, target: str, scheme: str = "grouped",
           log_target: bool = False, n_splits: int = 5,
           embargo_days: int = 3, allow_coordinates: bool = False,
           include_mlp: bool = False) -> tuple[pd.DataFrame, dict, object, list[str]]:
    """
    Cross-validate every baseline and model, returning pooled OOF predictions.

    Returns (oof_frame, metrics_dict, best_fitted_estimator, feature_names).
    """
    if target not in df.columns:
        raise KeyError(f"Target '{target}' not in the table. "
                       f"Available labels: {[c for c in df.columns if c in BASELINES or c == target]}")

    work = df.dropna(subset=[target]).reset_index(drop=True)
    group_col = resolve_group_column(work)
    LOGGER.info("Target '%s': %d rows, %d stations, %d groups (%s)",
                target, len(work), work["station_id"].nunique(),
                work[group_col].nunique(), group_col)

    work = add_missingness_indicators(work, SATELLITE_COLS)
    features = select_features(work, target, allow_coordinates=allow_coordinates)
    X = work[features]
    y = work[target].values.astype(float)

    splitter = SCHEMES[scheme](work, n_splits=n_splits, embargo_days=embargo_days)
    folds = list(splitter.split(X, y))
    if not folds:
        raise RuntimeError(f"Scheme '{scheme}' produced no usable folds.")
    LOGGER.info("Scheme '%s': %d folds", scheme, len(folds))
    LOGGER.info("Fold-1 split audit: %s",
                json.dumps(audit_split(work, *folds[0]), default=str))

    oof = pd.DataFrame(index=work.index)
    oof["y_true"] = y
    oof["station_id"] = work["station_id"].values
    oof["date"] = work["date"].values
    oof["month"] = pd.to_datetime(work["date"]).dt.month.values
    if group_col in work.columns:
        oof[group_col] = work[group_col].values

    for name, fn in BASELINES.items():
        preds = np.full(len(work), np.nan)
        for tr, te in folds:
            preds[te] = fn(work.iloc[tr], work.iloc[te], target)
        oof[f"pred_{name}"] = preds

    models = build_models(log_target=log_target, include_mlp=include_mlp)
    fitted: dict[str, object] = {}
    for name, estimator in models.items():
        preds = np.full(len(work), np.nan)
        last = None
        try:
            for tr, te in folds:
                est = clone(estimator)
                est.fit(X.iloc[tr], y[tr])
                preds[te] = est.predict(X.iloc[te])
                last = est
        except Exception as exc:                            # noqa: BLE001
            LOGGER.error("Model '%s' failed: %s", name, exc)
            continue
        oof[f"pred_{name}"] = preds
        fitted[name] = last
        ok = np.isfinite(preds)
        m = evaluate(y[ok], preds[ok])
        if m.get("insufficient_data"):
            LOGGER.warning("%-16s insufficient predictions", name)
            continue
        LOGGER.info("%-16s RMSE=%8.2f  MAE=%8.2f  R2=%7.3f  r=%6.3f  bias=%+8.2f",
                    name, m["rmse"], m["mae"], m["r2"], m["pearson_r"], m["mean_bias"])

    results: dict[str, dict] = {}
    for col in [c for c in oof.columns if c.startswith("pred_")]:
        mask = oof[col].notna()
        if int(mask.sum()) >= 30:
            results[col.replace("pred_", "")] = evaluate(
                oof.loc[mask, "y_true"], oof.loc[mask, col])

    best_name = None
    if results:
        scored = {k: v for k, v in results.items()
                  if k in fitted and np.isfinite(v.get("r2", np.nan))}
        if scored:
            best_name = max(scored, key=lambda k: scored[k]["r2"])

    return oof, results, (fitted.get(best_name), best_name), features


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train and compare surface-concentration models.")
    p.add_argument("--master", default="data/processed/master_features.csv")
    p.add_argument("--target", default="pm25")
    p.add_argument("--scheme", default="grouped", choices=list(SCHEMES))
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--embargo-days", type=int, default=3)
    p.add_argument("--log-target", action="store_true")
    p.add_argument("--allow-coordinates", action="store_true",
                   help="Include lat/lon. Run once to quantify the geography "
                        "contribution; do not leave on.")
    p.add_argument("--include-mlp", action="store_true")
    p.add_argument("--holdout-start", default=None,
                   help="e.g. 2024-01-01; reserved final test set, not used here.")
    p.add_argument("--outdir", default=None)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    df = pd.read_csv(args.master)
    if "doy_sin" not in df.columns:
        LOGGER.error("No engineered columns found. Run src.features.engineer first.")
        return 1

    if args.holdout_start:
        tr_idx, _ = temporal_holdout(df, args.holdout_start, args.embargo_days)
        LOGGER.info("Reserving %s onward as the final test set; not used here.",
                    args.holdout_start)
        df = df.iloc[tr_idx].reset_index(drop=True)

    oof, results, (best_est, best_name), features = run_cv(
        df, args.target, args.scheme, log_target=args.log_target,
        n_splits=args.n_splits, embargo_days=args.embargo_days,
        allow_coordinates=args.allow_coordinates, include_mlp=args.include_mlp)

    table = comparison_table(results)
    print("\n" + "=" * 86)
    print(f"MODEL COMPARISON - target={args.target}  scheme={args.scheme}  "
          f"log_target={args.log_target}")
    print("=" * 86)
    print(table.to_string())

    if "climatology" in table.index and best_name:
        bar = float(table.loc["climatology", "r2"])
        best_r2 = float(table.loc[best_name, "r2"])
        print(f"\nClimatology baseline R2 = {bar:.3f}")
        print(f"Best model: {best_name} (R2 = {best_r2:.3f}, gain = {best_r2 - bar:+.3f})")
        if best_r2 - bar < 0.05:
            print("\nWARNING: the best model barely beats climatology. The features "
                  "are adding little beyond location and season. Check satellite "
                  "availability and the collocation radius before tuning.")

    outdir = Path(args.outdir or f"outputs/models/{args.target}")
    outdir.mkdir(parents=True, exist_ok=True)
    table.to_csv(outdir / f"comparison_{args.scheme}.csv")
    oof.to_csv(outdir / f"oof_predictions_{args.scheme}.csv", index=False)

    if best_name:
        best_col = f"pred_{best_name}"
        evaluate_stratified(oof, "y_true", best_col, "station_id").to_csv(
            outdir / f"by_station_{args.scheme}.csv", index=False)
        evaluate_stratified(oof, "y_true", best_col, "month").to_csv(
            outdir / f"by_month_{args.scheme}.csv", index=False)
        evaluate_by_concentration(oof, "y_true", best_col).to_csv(
            outdir / f"by_concentration_{args.scheme}.csv", index=False)
        if best_est is not None:
            joblib.dump({"model": best_est, "features": features,
                         "target": args.target, "scheme": args.scheme,
                         "log_target": args.log_target},
                        outdir / f"best_model_{args.scheme}.joblib")
            LOGGER.info("Saved best model (%s) with its feature list.", best_name)

    LOGGER.info("Wrote results to %s", outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
