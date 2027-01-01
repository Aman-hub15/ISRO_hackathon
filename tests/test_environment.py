"""
test_environment.py - Verify the install before you waste a day on a
missing dependency.

Usage
-----
    python tests/test_environment.py

Exits 0 when every ESSENTIAL package imports. Optional packages are reported
but do not fail the check.
"""
from __future__ import annotations

import importlib
import sys

ESSENTIAL = [
    ("numpy", "arrays, masks, unit conversion"),
    ("pandas", "CPCB hourly->daily, master table, merges"),
    ("scipy", "statistics, KDTree collocation, interpolation"),
    ("matplotlib", "figures"),
    ("xarray", "ALL NetCDF/HDF I/O - the key library"),
    ("netCDF4", "Sentinel-5P group access"),
    ("sklearn", "models, CV, metrics"),
    ("joblib", "model persistence"),
    ("yaml", "project_config.yaml"),
    ("requests", "FIRMS API"),
]

GEOSPATIAL = [
    ("geopandas", "shapefiles, India masking (Phase 7)"),
    ("rasterio", "GeoTIFF output (Phase 7)"),
    ("cartopy", "publication maps (Phase 7)"),
    ("rioxarray", "raster + xarray bridge (Phase 7)"),
]

DATA_ACCESS = [
    ("ee", "Google Earth Engine - the main satellite path"),
    ("cdsapi", "ERA5 download"),
]

OPTIONAL = [
    ("xgboost", "gradient boosting alternative"),
    ("geemap", "interactive GEE maps in notebooks"),
    ("hdbscan", "Phase 9 clustering"),
    ("statsmodels", "partial correlation (Phase 12)"),
    ("seaborn", "figure styling"),
    ("h5netcdf", "alternative HDF5 engine"),
    ("pyhdf", "INSAT-3D HDF4 (only if using MOSDAC)"),
]


def check(group: list[tuple[str, str]], label: str) -> list[str]:
    print(f"\n{label}")
    print("-" * 68)
    failed = []
    for module, purpose in group:
        try:
            m = importlib.import_module(module)
            version = getattr(m, "__version__", "?")
            print(f"  OK      {module:<22} {version:<12} {purpose}")
        except ImportError as exc:
            print(f"  MISSING {module:<22} {'':<12} {purpose}")
            print(f"          -> {exc}")
            failed.append(module)
    return failed


def main() -> int:
    print("=" * 68)
    print(f"ENVIRONMENT CHECK   Python {sys.version.split()[0]}")
    print("=" * 68)

    f1 = check(ESSENTIAL, "ESSENTIAL - nothing works without these")
    f2 = check(GEOSPATIAL, "GEOSPATIAL - needed from Phase 7")
    f3 = check(DATA_ACCESS, "DATA ACCESS - needed from Phase 3")
    f4 = check(OPTIONAL, "OPTIONAL - nice to have")

    print("\n" + "=" * 68)
    blocking = f1 + f3
    if blocking:
        print(f"FAILED: {len(blocking)} essential package(s) missing: {blocking}")
        print("\nFix with:\n  conda env create -f environment.yml && conda activate aqi")
        return 1

    if f2:
        print(f"PASSED with warnings: geospatial packages missing {f2}")
        print("You can run Phases 1-6; install these before Phase 7.")
    else:
        print("PASSED: all essential and geospatial packages present.")
    if f4:
        print(f"Optional not installed (fine): {f4}")

    # Earth Engine needs authentication as well as installation.
    print("\nNext: authenticate Earth Engine if you have not already:")
    print("  earthengine authenticate")
    print("  python -c \"import ee; ee.Initialize(project='YOUR-PROJECT'); print('ee ok')\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
