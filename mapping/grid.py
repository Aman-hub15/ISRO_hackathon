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
    satellite_dir = Path(satellite_dir)
    stamp = pd.Timestamp(date).strftime("%Y%m%d")
    out = grid.copy()

    products = {"no2_col": "no2", "hcho_col": "hcho",
                "co_col": "co", "aod_055": "aod"}

    try:
        import rioxarray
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
            lat = xr.DataArray(out["latitude"].values, dims="cell")
            lon = xr.DataArray(out["longitude"].values, dims="cell")
            ykey = "y" if "y" in da.dims else "latitude"
            xkey = "x" if "x" in da.dims else "longitude"
            picked = da.sel({ykey: lat, xkey: lon}, method="nearest")
            out[col] = np.asarray(picked.values, dtype=float).ravel()
            out[f"{col}_count"] = np.where(np.isfinite(out[col]), 30, 0)
            LOGGER.info("Attached %s from %s: %.1f%% non-null",
                        col, path.name, 100 * out[col].notna().mean())
        except Exception as exc:
            LOGGER.error("Could not read %s (%s); column left NaN.", path.name, exc)
            out[col] = np.nan
            out[f"{col}_count"] = 0

    return out


def attach_era5(grid: pd.DataFrame, date: str,
                era5_dir: str | Path) -> pd.DataFrame:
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
    from src.features.engineer import add_physical_features, add_temporal_features

    grid = make_grid(bbox, resolution)
    grid = mask_to_india(grid, india_shapefile)
    grid["date"] = pd.Timestamp(date).date()
    grid["station_id"] = grid["cell_id"]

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
