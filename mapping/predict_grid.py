"""
predict_grid.py - Apply trained models over the grid and compute AQI maps.

PHASE 7. Takes the .joblib bundles saved by models/train.py, predicts every
pollutant on the grid, runs the CPCB AQI engine, and writes a tidy table plus
optional GeoTIFF rasters.

TWO GATES BEFORE A MAP IS PRODUCED
----------------------------------
1. PHYSICS GATE. Every model is checked with
   interpret.physical_consistency_check on blh_daily. A model that predicts
   HIGHER surface concentration under a DEEPER boundary layer has learned an
   artefact and will fail exactly where it cannot be validated. Pass
   --skip-physics-check only to inspect a known-bad model deliberately.

2. FEATURE PARITY GATE. grid.verify_feature_parity refuses to predict when
   too much of the training feature space is absent from the grid.

Input  : outputs/models/<pollutant>/best_model_grouped.joblib
         data/intermediate/grid_features_<date>.csv
Output : outputs/maps/grid_predictions_<date>.csv
         outputs/maps/aqi_<date>.tif            (optional)

Usage
-----
    python -m src.mapping.predict_grid \
        --grid data/intermediate/grid_features_20231105.csv \
        --models-dir outputs/models \
        --pollutants pm25 pm10 no2 co o3 \
        --out outputs/maps/grid_predictions_20231105.csv --write-raster
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.aqi.aqi_engine import compute_aqi_frame
from src.mapping.grid import verify_feature_parity

LOGGER = logging.getLogger(__name__)

DEFAULT_POLLUTANTS = ["pm25", "pm10", "no2", "co", "o3"]


def load_model_bundle(models_dir: str | Path, pollutant: str,
                      scheme: str = "grouped") -> dict | None:
    """
    Load one trained model bundle, which carries its own feature list.

    train.py saves {"model", "features", "target", "scheme", "log_target"}
    together on purpose: a model without its exact feature list and order
    cannot be applied safely months later.
    """
    path = Path(models_dir) / pollutant / f"best_model_{scheme}.joblib"
    if not path.exists():
        LOGGER.warning("No model for '%s' at %s", pollutant, path)
        return None
    bundle = joblib.load(path)
    LOGGER.info("Loaded %s model: %d features, log_target=%s",
                pollutant, len(bundle["features"]), bundle.get("log_target"))
    return bundle


def run_physics_gate(bundle: dict, grid: pd.DataFrame,
                     pollutant: str) -> tuple[bool, float]:
    """
    Partial-dependence check on boundary layer height.

    Deeper mixing must mean lower surface concentration. A positive slope
    means the model fitted a spurious correlation, and its grid predictions
    are not trustworthy anywhere outside the training stations.
    """
    from src.models.interpret import physical_consistency_check

    features = bundle["features"]
    X = grid.reindex(columns=features)
    if "blh_daily" not in X.columns or X["blh_daily"].notna().sum() < 20:
        LOGGER.warning("%s: cannot run the physics gate (blh_daily absent or "
                       "empty on this grid).", pollutant)
        return True, float("nan")

    sample = X.dropna(subset=["blh_daily"])
    if len(sample) > 3000:
        sample = sample.sample(3000, random_state=42)

    curve = physical_consistency_check(bundle["model"], sample, "blh_daily")
    if curve.empty:
        return True, float("nan")
    slope = float(curve.attrs.get("slope", float("nan")))
    ok = slope < 0
    LOGGER.log(logging.INFO if ok else logging.ERROR,
               "%s physics gate: BLH partial-dependence slope = %.5g (%s)",
               pollutant, slope, "PASS" if ok else "FAIL - deeper mixing "
               "predicts HIGHER concentration")
    return ok, slope


def predict_pollutants(grid: pd.DataFrame, models_dir: str | Path,
                       pollutants=DEFAULT_POLLUTANTS, scheme: str = "grouped",
                       skip_physics_check: bool = False,
                       max_missing_frac: float = 0.35) -> tuple[pd.DataFrame, dict]:
    """
    Predict every pollutant on the grid. Returns (frame, report).

    Predictions are clipped at zero: a negative concentration is physically
    impossible, and a regression can produce one at the clean end.
    """
    out = grid.copy()
    report: dict = {"pollutants": {}, "scheme": scheme}

    for pollutant in pollutants:
        bundle = load_model_bundle(models_dir, pollutant, scheme)
        if bundle is None:
            report["pollutants"][pollutant] = {"status": "no model"}
            continue

        features = bundle["features"]
        parity = verify_feature_parity(out, features, max_missing_frac)

        if not skip_physics_check:
            ok, slope = run_physics_gate(bundle, out, pollutant)
            if not ok:
                report["pollutants"][pollutant] = {
                    "status": "FAILED physics gate", "blh_slope": slope,
                    "parity": parity}
                LOGGER.error("Refusing to map %s: it violates boundary-layer "
                             "physics. Investigate before producing maps, or "
                             "pass --skip-physics-check to override knowingly.",
                             pollutant)
                continue
        else:
            slope = float("nan")

        X = out.reindex(columns=features)
        preds = bundle["model"].predict(X)
        preds = np.clip(np.asarray(preds, dtype=float), 0.0, None)
        col = f"{pollutant}_pred"
        out[col] = preds

        report["pollutants"][pollutant] = {
            "status": "ok", "blh_slope": slope, "parity": parity,
            "median_pred": float(np.nanmedian(preds)),
            "p95_pred": float(np.nanpercentile(preds, 95)),
        }
        LOGGER.info("%s: predicted on %d cells, median %.1f, p95 %.1f",
                    pollutant, len(out), np.nanmedian(preds),
                    np.nanpercentile(preds, 95))

    return out, report


def add_aqi(grid: pd.DataFrame, pollutants=DEFAULT_POLLUTANTS) -> pd.DataFrame:
    """Run the CPCB AQI engine over the predicted columns."""
    mapping = {p: f"{p}_pred" for p in pollutants if f"{p}_pred" in grid.columns}
    if not mapping:
        raise RuntimeError("No predicted pollutant columns; nothing to index.")
    missing_pm = not any(p in mapping for p in ("pm25", "pm10"))
    if missing_pm:
        LOGGER.error("Neither PM2.5 nor PM10 was predicted. The CPCB AQI "
                     "cannot be computed without one of them, so every cell "
                     "will be invalid. Model PM10 as well.")
    return compute_aqi_frame(grid, mapping, require_minimum=True)


def add_uncertainty_layer(grid: pd.DataFrame,
                          pollutants=DEFAULT_POLLUTANTS) -> pd.DataFrame:
    """
    A data-availability confidence layer to publish beside every map.

    A map with no gaps shown is a lie about a cloudy day. This builds a
    simple, honest 0-1 confidence score from how many satellite inputs were
    actually observed in each cell, and a categorical label for the legend.

    This is availability confidence, NOT a prediction interval. A genuine
    prediction interval needs quantile regression or a model ensemble; that
    is a Phase 12 extension, and the distinction must be stated in the caption.
    """
    out = grid.copy()
    sat_cols = [c for c in ("no2_col", "hcho_col", "co_col", "aod_055")
                if c in out.columns]
    if not sat_cols:
        out["confidence"] = np.nan
        out["confidence_label"] = "unknown"
        return out

    observed = out[sat_cols].notna().sum(axis=1) / len(sat_cols)
    out["confidence"] = observed.round(3)
    out["confidence_label"] = pd.cut(
        observed, bins=[-0.01, 0.25, 0.5, 0.75, 1.0],
        labels=["very low", "low", "moderate", "high"])

    LOGGER.info("Confidence layer from %d satellite inputs: %.1f%% of cells "
                "'high', %.1f%% 'very low'",
                len(sat_cols), 100 * (observed >= 0.75).mean(),
                100 * (observed <= 0.25).mean())
    return out


def write_rasters(grid: pd.DataFrame, outdir: str | Path, date: str,
                  resolution: float = 0.1,
                  columns: list[str] | None = None) -> list[Path]:
    """
    Write one GeoTIFF per column, EPSG:4326.

    GeoTIFF rather than PNG for anything a GIS will consume: it carries the
    coordinate reference system, so the layer can be overlaid on other data
    without re-registration.
    """
    try:
        import rasterio
        from rasterio.transform import from_origin
    except ImportError:
        LOGGER.error("rasterio not installed; skipping rasters.")
        return []

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp(date).strftime("%Y%m%d")

    columns = columns or [c for c in grid.columns
                          if c.endswith("_pred") or c in ("aqi", "confidence")]
    lats = np.sort(grid["latitude"].unique())[::-1]        # north to south
    lons = np.sort(grid["longitude"].unique())
    lut = {(round(la, 6), round(lo, 6)): i
           for i, (la, lo) in enumerate(zip(grid["latitude"], grid["longitude"]))}

    transform = from_origin(lons.min() - resolution / 2,
                            lats.max() + resolution / 2,
                            resolution, resolution)
    written = []
    for col in columns:
        if col not in grid.columns or not np.issubdtype(grid[col].dtype, np.number):
            continue
        arr = np.full((len(lats), len(lons)), np.nan, dtype="float32")
        values = grid[col].values
        for r, la in enumerate(lats):
            for c, lo in enumerate(lons):
                idx = lut.get((round(la, 6), round(lo, 6)))
                if idx is not None:
                    arr[r, c] = values[idx]
        path = outdir / f"{col}_{stamp}.tif"
        with rasterio.open(path, "w", driver="GTiff",
                           height=arr.shape[0], width=arr.shape[1], count=1,
                           dtype="float32", crs="EPSG:4326",
                           transform=transform, nodata=np.nan,
                           compress="deflate") as dst:
            dst.write(arr, 1)
            dst.update_tags(date=str(date), source="Surface AQI project",
                            variable=col)
        written.append(path)
    LOGGER.info("Wrote %d GeoTIFF(s) to %s", len(written), outdir)
    return written


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Predict pollutants and AQI over the grid.")
    p.add_argument("--grid", required=True, help="grid feature CSV from grid.py")
    p.add_argument("--models-dir", default="outputs/models")
    p.add_argument("--pollutants", nargs="+", default=DEFAULT_POLLUTANTS)
    p.add_argument("--scheme", default="grouped")
    p.add_argument("--skip-physics-check", action="store_true",
                   help="Override the BLH partial-dependence gate. Only for "
                        "deliberately inspecting a known-bad model.")
    p.add_argument("--max-missing-frac", type=float, default=0.35)
    p.add_argument("--resolution", type=float, default=0.1)
    p.add_argument("--write-raster", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    grid = pd.read_csv(args.grid)
    date = str(grid["date"].iloc[0]) if "date" in grid.columns else "unknown"
    LOGGER.info("Grid for %s: %d cells", date, len(grid))

    grid, report = predict_pollutants(
        grid, args.models_dir, args.pollutants, args.scheme,
        args.skip_physics_check, args.max_missing_frac)

    predicted = [p for p, r in report["pollutants"].items() if r.get("status") == "ok"]
    if not predicted:
        LOGGER.error("No pollutant was predicted; nothing to map.")
        return 1

    grid = add_aqi(grid, args.pollutants)
    grid = add_uncertainty_layer(grid, args.pollutants)

    stamp = pd.Timestamp(date).strftime("%Y%m%d") if date != "unknown" else "unknown"
    out = args.out or f"outputs/maps/grid_predictions_{stamp}.csv"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out, index=False)
    LOGGER.info("Wrote %s", out)

    if args.write_raster:
        write_rasters(grid, Path(out).parent, date, args.resolution)

    valid = grid["aqi_valid"].sum() if "aqi_valid" in grid.columns else 0
    LOGGER.info("SUMMARY %s: %d/%d cells with a valid AQI; predicted %s",
                date, int(valid), len(grid), predicted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
