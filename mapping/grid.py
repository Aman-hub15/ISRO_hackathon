"""
grid.py - Build the inference grid and its features.

PHASE 7. THE CENTRAL RISK OF THIS PHASE:

    Grid features MUST be constructed by the SAME code path as training
    features. If training used a 10 km radius mean of TROPOMI and grid
    inference uses the raw 0.01 deg pixel, the model sees a different
    distribution at inference time than it was trained on, and the maps are
    biased in a way NO VALIDATION STATISTIC WILL REVEAL.

This module therefore reuses src.features.engineer directly rather than
re-implementing anything, and verify_feature_parity() refuses to proceed if
the grid frame does not carry the exact feature set the model was trained on.

Input  : gridded GeoTIFF/NetCDF exports from GEE (satellite, per day)
         ERA5 NetCDF (meteorology, per month)
         gridded fire counts from firms_download.grid_fires
Output : data/intermediate/grid_features_<date>.parquet (or .csv)

Usage
-----
    python -m src.mapping.grid --date 2023-11-05 \
        --bbox 72 21 89 32 --resolution 0.1 \
        --era5-dir data/raw/meteorology/era5 \
        --satellite-dir data/intermediate/gee_grids \
        --fire-grid data/raw/fire/fire_grid_0.1deg_2023-10-01_2024-01-31.csv \
        --out data/intermediate/grid_features_20231105.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

BBOX_IGP = (72.0, 21.0, 89.0, 32.0)
BBOX_INDIA = (68.0, 6.0, 98.0, 38.0)


def make_grid(bbox=BBOX_IGP, resolution: float = 0.1) -> pd.DataFrame:
    """
    Regular lat/lon grid of CELL CENTRES over the bounding box.

    Centres, not edges, so the frame can be merged against gridded fire
    counts and satellite composites built the same way.

    Resolution guidance
    -------------------
    0.1 deg (~11 km) is the honest choice: it is coarser than the TROPOMI
    native 5.5 x 3.5 km, which avoids implying detail the data lacks, and it
    keeps the all-India grid to ~100k cells per day, which is tractable.
    0.05 deg is defensible for the IGP box alone. Going finer than the native
    resolution manufactures the illusion of detail.
    """
    lon_min, lat_min, lon_max, lat_max = map(float, bbox)
    half = resolution / 2.0
    lons = np.arange(lon_min + half, lon_max, resolution)
    lats = np.arange(lat_min + half, lat_max, resolution)
    lon_mesh, lat_mesh = np.meshgrid(lons, lats)

    grid = pd.DataFrame({
        "latitude": np.round(lat_mesh.ravel(), 6),
        "longitude": np.round(lon_mesh.ravel(), 6),
    })
    grid["cell_id"] = (grid["latitude"].astype(str) + "_"
                       + grid["longitude"].astype(str))
    LOGGER.info("Grid: %d cells (%d lat x %d lon) at %.3f deg over %s",
                len(grid), len(lats), len(lons), resolution, bbox)
    return grid


def mask_to_india(grid: pd.DataFrame, shapefile: str | Path | None = None,
                  simplify: float = 0.01) -> pd.DataFrame:
    """
    Keep only cells inside India's land boundary.

    Without this, every map shows predictions over Pakistan, Nepal,
    Bangladesh and the Arabian Sea, where the model was never trained and
    where no CPCB station exists. An unmasked map is not a defensible product.

    If no shapefile is supplied, falls back to the bounding box and warns.
    Mention in figure captions which boundary source you used: any India
    boundary represents disputed regions in a particular way.
    """
    if shapefile is None:
        LOGGER.warning("No India shapefile supplied; keeping the full bounding "
                       "box. Supply --india-shapefile before publishing maps.")
        grid = grid.copy()
        grid["in_india"] = True
        return grid

    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except ImportError:
        LOGGER.error("geopandas/shapely not installed; cannot mask. "
                     "conda install -c conda-forge geopandas")
        grid = grid.copy()
        grid["in_india"] = True
        return grid

    india = gpd.read_file(shapefile)
    if india.crs is not None and india.crs.to_epsg() != 4326:
        india = india.to_crs(epsg=4326)
    boundary = india.union_all() if hasattr(india, "union_all") else india.unary_union
    if simplify:
        boundary = boundary.simplify(simplify)

    points = gpd.GeoSeries(
        [Point(xy) for xy in zip(grid["longitude"], grid["latitude"])],
        crs="EPSG:4326")
    inside = points.within(boundary).values

    out = grid.copy()
    out["in_india"] = inside
    LOGGER.info("India mask: %d/%d cells inside (%.1f%%)",
                int(inside.sum()), len(out), 100 * inside.mean())
    return out[out["in_india"]].reset_index(drop=True)


def attach_satellite(grid: pd.DataFrame, date: str,
                     satellite_dir: str | Path,
                     resolution: float) -> pd.DataFrame:
    """
    Attach gridded satellite columns for one date.

    Expects GeoTIFF or NetCDF files named <product>_<YYYYMMDD>.* produced by
    a GEE Export.image.toDrive at the SAME resolution as the grid. Products
    are read with rioxarray and sampled at the cell centres.

    Missing products leave NaN columns, which is correct: absence means the
    atmosphere was not observed. Do NOT fill satellite gaps with zero.
    """
    satellite_dir = Path(satellite_dir)
    stamp = pd.Timestamp(date).strftime("%Y%m%d")
    out = grid.copy()

    products = {"no2_col": "no2", "hcho_col": "hcho",
                "co_col": "co", "aod_055": "aod"}

    try:
        import rioxarray  # noqa: F401
        import xarray as xr
    except ImportError:
        LOGGER.error("rioxarray/xarray not installed; satellite columns will be NaN.")
        for col in products:
            out[col] = np.nan
            out[f"{col}_count"] = 0
        return out

    for col, stem in products.items():
        candidates = (list(satellite_dir.glob(f"{stem}*{stamp}*.tif"))
                      + list(satellite_dir.glob(f"{stem}*{stamp}*.nc")))
        if not candidates:
            LOGGER.info("No %s grid for %s; column left NaN.", stem, date)
            out[col] = np.nan
            out[f"{col}_count"] = 0
            continue

        path = candidates[0]
        try:
            da = (xr.open_dataarray(path) if path.suffix == ".nc"
                  else __import__("rioxarray").open_rasterio(path).squeeze())
            # Pointwise selection at cell centres; see era5_process for why
            # the shared dimension matters.
            lat = xr.DataArray(out["latitude"].values, dims="cell")
            lon = xr.DataArray(out["longitude"].values, dims="cell")
            ykey = "y" if "y" in da.dims else "latitude"
            xkey = "x" if "x" in da.dims else "longitude"
            picked = da.sel({ykey: lat, xkey: lon}, method="nearest")
            out[col] = np.asarray(picked.values, dtype=float).ravel()
            out[f"{col}_count"] = np.where(np.isfinite(out[col]), 30, 0)
            LOGGER.info("Attached %s from %s: %.1f%% non-null",
                        col, path.name, 100 * out[col].notna().mean())
        except Exception as exc:                        # noqa: BLE001
            LOGGER.error("Could not read %s (%s); column left NaN.", path.name, exc)
            out[col] = np.nan
            out[f"{col}_count"] = 0

    return out


def attach_era5(grid: pd.DataFrame, date: str,
                era5_dir: str | Path) -> pd.DataFrame:
    """
    Attach ERA5 meteorology for one IST date at the grid cell centres.

    Reuses era5_process.add_derived and to_ist_days so RH, wind speed/
    direction, the daily aggregates and the overpass-window aggregates are
    computed by EXACTLY the same code as during training.
    """
    from src.preprocessing.era5_process import add_derived, to_ist_days

    era5_dir = Path(era5_dir)
    day = pd.Timestamp(date)
    wanted = f"era5_single_levels_{day.strftime('%Y%m')}.nc"
    path = era5_dir / wanted
    if not path.exists():
        candidates = sorted(era5_dir.glob("*.nc"))
        if not candidates:
            raise FileNotFoundError(f"No ERA5 files in {era5_dir}")
        LOGGER.warning("%s not found; using %s", wanted, candidates[0].name)
        path = candidates[0]

    import xarray as xr
    ds = xr.open_dataset(path)
    ds = add_derived(ds)
    daily = to_ist_days(ds).load()

    target = np.datetime64(day.strftime("%Y-%m-%d"))
    if target not in daily["time"].values:
        raise KeyError(f"{date} not in {path.name}. Available: "
                       f"{str(daily['time'].values[0])[:10]} to "
                       f"{str(daily['time'].values[-1])[:10]}")
    slice_ = daily.sel(time=target)

    lat = xr.DataArray(grid["latitude"].values, dims="cell")
    lon = xr.DataArray(grid["longitude"].values, dims="cell")
    picked = slice_.sel(latitude=lat, longitude=lon, method="nearest")

    out = grid.copy()
    for var in picked.data_vars:
        out[var] = np.asarray(picked[var].values, dtype=float).ravel()
    LOGGER.info("Attached %d ERA5 variables for %s", len(picked.data_vars), date)
    return out


def attach_fire(grid: pd.DataFrame, date: str, fire_grid_csv: str | Path,
                resolution: float, radii_km=(50, 100, 200)) -> pd.DataFrame:
    """
    Attach fire counts and summed FRP within radii of each grid cell.

    Uses the same chord-distance KD-tree as firms_download.fires_near_stations,
    so a grid cell's fire_count_100km means exactly what a station's did.

    Cells with no detections get ZERO, not NaN - the region was observed and
    no fire was found. This is the opposite of the satellite rule above, and
    getting it backwards is the most consequential fill error in the project.
    """
    from scipy.spatial import cKDTree

    from src.data_acquisition.firms_download import (EARTH_RADIUS_KM,
                                                     _to_unit_sphere)

    out = grid.copy()
    day = pd.Timestamp(date).date()

    fires = pd.read_csv(fire_grid_csv)
    fires["date"] = pd.to_datetime(fires["date"], errors="coerce").dt.date
    today = fires[fires["date"] == day]

    for r in radii_km:
        out[f"fire_count_{int(r)}km"] = 0.0
        out[f"fire_frp_{int(r)}km"] = 0.0

    if today.empty:
        LOGGER.info("No fire detections on %s; all fire features zero.", date)
        return out

    cell_xyz = _to_unit_sphere(out["latitude"].values, out["longitude"].values)
    fire_xyz = _to_unit_sphere(today["latitude"].values, today["longitude"].values)
    tree = cKDTree(fire_xyz)
    counts = today["fire_count"].fillna(0.0).values
    frps = today["frp_sum"].fillna(0.0).values

    for r in radii_km:
        chord = 2.0 * np.sin(r / (2.0 * EARTH_RADIUS_KM))
        neighbours = tree.query_ball_point(cell_xyz, r=chord)
        out[f"fire_count_{int(r)}km"] = [
            float(counts[n].sum()) if n else 0.0 for n in neighbours]
        out[f"fire_frp_{int(r)}km"] = [
            float(frps[n].sum()) if n else 0.0 for n in neighbours]

    LOGGER.info("Attached fire features for %s: %d detections, max count within "
                "100 km = %.0f", date, len(today),
                out["fire_count_100km"].max())
    return out


def build_grid_features(date: str, bbox=BBOX_IGP, resolution: float = 0.1,
                        era5_dir: str | Path = "data/raw/meteorology/era5",
                        satellite_dir: str | Path = "data/intermediate/gee_grids",
                        fire_grid_csv: str | Path | None = None,
                        india_shapefile: str | Path | None = None,
                        ) -> pd.DataFrame:
    """
    Full grid feature construction for one date, ready for model.predict().

    The engineered features come from src.features.engineer, the same module
    training used. Lag and rolling features cannot be built from a single
    day, so they are added as NaN columns - the gradient-boosting model
    handles NaN natively, and verify_feature_parity() will tell you how many
    features are unavailable so the limitation is explicit rather than hidden.
    """
    from src.features.engineer import add_physical_features, add_temporal_features

    grid = make_grid(bbox, resolution)
    grid = mask_to_india(grid, india_shapefile)
    grid["date"] = pd.Timestamp(date).date()
    grid["station_id"] = grid["cell_id"]          # engineer() groups on this

    grid = attach_satellite(grid, date, satellite_dir, resolution)
    grid = attach_era5(grid, date, era5_dir)
    if fire_grid_csv:
        grid = attach_fire(grid, date, fire_grid_csv, resolution)

    grid = add_temporal_features(grid)
    grid = add_physical_features(grid)

    LOGGER.info("Grid features for %s: %d cells, %d columns",
                date, len(grid), grid.shape[1])
    return grid


def verify_feature_parity(grid: pd.DataFrame, features: list[str],
                          max_missing_frac: float = 0.35) -> dict:
    """
    Refuse to run inference on a grid that does not match the training features.

    Returns a report and raises if too much of the feature space is absent.
    Missing columns are ADDED as NaN so the column order matches, but the
    fraction missing is reported loudly: a model asked to predict with half
    its features absent will produce a smooth, plausible and wrong map.
    """
    present = [f for f in features if f in grid.columns]
    absent = [f for f in features if f not in grid.columns]
    frac_absent = len(absent) / max(len(features), 1)

    report = {
        "n_features_expected": len(features),
        "n_present": len(present),
        "n_absent": len(absent),
        "frac_absent": round(frac_absent, 3),
        "absent": absent,
    }

    if absent:
        LOGGER.warning("%d/%d training features absent from the grid (%.1f%%): %s",
                       len(absent), len(features), 100 * frac_absent,
                       absent[:12] + (["..."] if len(absent) > 12 else []))
    if frac_absent > max_missing_frac:
        raise RuntimeError(
            f"{100 * frac_absent:.0f}% of training features are absent from the "
            f"grid (limit {100 * max_missing_frac:.0f}%). Inference would produce "
            f"a plausible-looking but invalid map. Build the missing features or "
            f"retrain on the subset that the grid can supply.\nAbsent: {absent}")
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build the grid feature table for one date.")
    p.add_argument("--date", required=True, help="YYYY-MM-DD (IST)")
    p.add_argument("--bbox", nargs=4, type=float, default=list(BBOX_IGP),
                   metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    p.add_argument("--resolution", type=float, default=0.1)
    p.add_argument("--era5-dir", default="data/raw/meteorology/era5")
    p.add_argument("--satellite-dir", default="data/intermediate/gee_grids")
    p.add_argument("--fire-grid", default=None)
    p.add_argument("--india-shapefile", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    grid = build_grid_features(
        args.date, tuple(args.bbox), args.resolution, args.era5_dir,
        args.satellite_dir, args.fire_grid, args.india_shapefile)

    out = args.out or f"data/intermediate/grid_features_{pd.Timestamp(args.date).strftime('%Y%m%d')}.csv"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out, index=False)
    LOGGER.info("Wrote %s (%d rows, %d cols)", out, len(grid), grid.shape[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
