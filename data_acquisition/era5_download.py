from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

LOGGER = logging.getLogger(__name__)

DATASET = "reanalysis-era5-single-levels"

VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "surface_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "boundary_layer_height",
    "total_precipitation",
    "surface_solar_radiation_downwards",
]

ALL_HOURS = [f"{h:02d}:00" for h in range(24)]
ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]

CITATION = ("Hersbach, H. et al. (2020): ERA5 hourly data on single levels "
            "from 1940 to present. Copernicus Climate Change Service (C3S) "
            "Climate Data Store (CDS).")


def month_range(start: str, end: str) -> list[tuple[int, int]]:
    y0, m0 = (int(x) for x in start.split("-"))
    y1, m1 = (int(x) for x in end.split("-"))
    out, y, m = [], y0, m0
    while (y, m) <= (y1, m1):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def build_request(year: int, month: int,
                  bbox: tuple[float, float, float, float]) -> dict:
    lon_min, lat_min, lon_max, lat_max = bbox
    return {
        "product_type": ["reanalysis"],
        "variable": VARIABLES,
        "year": [str(year)],
        "month": [f"{month:02d}"],
        "day": ALL_DAYS,
        "time": ALL_HOURS,
        "area": [lat_max, lon_min, lat_min, lon_max],
        "grid": [0.25, 0.25],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def download_month(client, year: int, month: int,
                   bbox: tuple[float, float, float, float], outdir: Path,
                   overwrite: bool = False) -> Path:
    from src.utils.manifest import write_manifest

    outdir.mkdir(parents=True, exist_ok=True)
    target = outdir / f"era5_single_levels_{year}{month:02d}.nc"

    if target.exists() and not overwrite:
        LOGGER.info("Already present, skipping: %s", target.name)
        return target

    request = build_request(year, month, bbox)
    LOGGER.info("Requesting %s %04d-%02d (this may queue for several minutes)...",
                DATASET, year, month)
    client.retrieve(DATASET, request, str(target))

    write_manifest(target, source="Copernicus Climate Data Store",
                   dataset=DATASET, request=request, citation=CITATION,
                   compute_hash=False)
    LOGGER.info("Wrote %s (%.1f MB)", target.name, target.stat().st_size / 1e6)
    return target


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Download ERA5 single-level data month by month.")
    p.add_argument("--start", required=True, help="YYYY-MM")
    p.add_argument("--end", required=True, help="YYYY-MM (inclusive)")
    p.add_argument("--bbox", nargs=4, type=float, default=[72.0, 21.0, 89.0, 32.0],
                   metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    p.add_argument("--outdir", default="data/raw/meteorology/era5")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    try:
        import cdsapi
    except ImportError:
        LOGGER.error("cdsapi is not installed. Run: pip install cdsapi")
        return 2

    try:
        client = cdsapi.Client()
    except Exception as exc:
        LOGGER.error("Could not create a CDS client: %s", exc)
        LOGGER.error("Check ~/.cdsapirc exists with your url and key.")
        return 2

    outdir = Path(args.outdir)
    months = month_range(args.start, args.end)
    LOGGER.info("Will retrieve %d month(s) into %s", len(months), outdir)

    failures = []
    for year, month in months:
        try:
            download_month(client, year, month, tuple(args.bbox), outdir, args.overwrite)
        except Exception as exc:
            LOGGER.error("Failed %04d-%02d: %s", year, month, exc)
            failures.append((year, month))

    if failures:
        LOGGER.error("Failed months: %s - rerun the same command; completed "
                     "months are skipped automatically.", failures)
        return 1
    LOGGER.info("All months retrieved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
