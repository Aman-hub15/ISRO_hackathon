"""
make_maps.py - Publication-quality maps with Cartopy.

PHASE 7. The deliverable for Objective 1.

EVERY MAP CARRIES ITS DATA-AVAILABILITY LAYER. A map with no gaps shown is a
lie about a cloudy day, so cells without enough satellite input are hatched
rather than silently interpolated, and the caption states the native
resolution rather than the (finer) grid resolution.

The AQI map uses the CPCB category colours and a DISCRETE colourbar, because
the AQI is a categorical health communication, not a continuous field. The
pollutant maps use continuous scales.

Input  : outputs/maps/grid_predictions_<date>.csv
Output : outputs/figures/map_aqi_<date>.png, map_<pollutant>_<date>.png,
         map_dominant_<date>.png

Usage
-----
    python -m src.mapping.make_maps \
        --predictions outputs/maps/grid_predictions_20231105.csv \
        --outdir outputs/figures --stations data/raw/cpcb/stations.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

from src.aqi.breakpoints import AQI_CATEGORIES, AQI_COLOURS

LOGGER = logging.getLogger(__name__)

POLLUTANT_LABELS = {
    "pm25": r"PM$_{2.5}$  ($\mu$g m$^{-3}$)",
    "pm10": r"PM$_{10}$  ($\mu$g m$^{-3}$)",
    "no2":  r"NO$_2$  ($\mu$g m$^{-3}$)",
    "so2":  r"SO$_2$  ($\mu$g m$^{-3}$)",
    "co":   r"CO  (mg m$^{-3}$)",
    "o3":   r"O$_3$  ($\mu$g m$^{-3}$)",
}

# Native TROPOMI resolution, stated in every caption so the grid resolution
# is never mistaken for the information content.
NATIVE_NOTE = ("Native satellite resolution 5.5 x 3.5 km (CO 7 x 5.5 km); "
               "grid shown at {res} deg. Clear-sky retrievals only.")


def _pivot(df: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tidy grid frame -> (lons, lats, 2-D array) for pcolormesh."""
    grid = df.pivot_table(index="latitude", columns="longitude",
                          values=column, aggfunc="first")
    return grid.columns.values, grid.index.values, grid.values


def _base_axes(bbox, figsize=(10, 9), title: str = ""):
    """
    A Cartopy axes with coastlines, borders and a graticule.

    PlateCarree is used deliberately: it keeps the lat/lon grid rectangular,
    which matches the data's own geometry and avoids resampling. For a
    publication figure covering all of India, a Lambert Conformal Conic
    centred on the subcontinent would preserve shape better - swap the
    projection here and Cartopy reprojects the pcolormesh automatically.
    """
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ImportError:
        LOGGER.warning("cartopy not installed; falling back to a plain axes "
                       "with no coastlines.")
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlim(bbox[0], bbox[2])
        ax.set_ylim(bbox[1], bbox[3])
        ax.set_xlabel("Longitude (degrees east)")
        ax.set_ylabel("Latitude (degrees north)")
        ax.set_title(title)
        return fig, ax, None

    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": proj})
    ax.set_extent([bbox[0], bbox[2], bbox[1], bbox[3]], crs=proj)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5,
                   edgecolor="#555555")
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.3,
                   edgecolor="#999999", alpha=0.6)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#eef3f7")
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.4)
    gl.top_labels = gl.right_labels = False
    ax.set_title(title, pad=12)
    return fig, ax, proj


def _hatch_low_confidence(ax, df: pd.DataFrame, proj,
                          threshold: float = 0.25) -> int:
    """
    Overlay hatching where too few satellite inputs were observed.

    Hatching rather than blanking: the prediction still exists (the
    meteorology was available), but the reader must know it rests on little
    or no satellite information.
    """
    if "confidence" not in df.columns:
        return 0
    low = df[df["confidence"] <= threshold]
    if low.empty:
        return 0
    kw = {"transform": proj} if proj is not None else {}
    ax.scatter(low["longitude"], low["latitude"], s=2, marker="x",
               color="#444444", alpha=0.35, linewidths=0.4,
               label=f"low satellite coverage (<={threshold:.0%})", **kw)
    return len(low)


def map_aqi(df: pd.DataFrame, outdir: Path, date: str, bbox,
            resolution: float = 0.1,
            stations: pd.DataFrame | None = None) -> Path:
    """
    The AQI map, with CPCB category colours and a DISCRETE colourbar.

    Discrete because the AQI is a categorical health message: a reader must
    be able to tell 'Poor' from 'Very poor' at a glance, which a continuous
    ramp actively hinders.
    """
    lons, lats, values = _pivot(df, "aqi")
    bounds = [0] + [hi for _, hi, _ in AQI_CATEGORIES]
    colours = [AQI_COLOURS[name] for _, _, name in AQI_CATEGORIES]
    cmap = ListedColormap(colours)
    cmap.set_bad("#f2f2f2")
    norm = BoundaryNorm(bounds, cmap.N)

    title = f"CPCB National AQI - {date}"
    fig, ax, proj = _base_axes(bbox, title=title)
    kw = {"transform": proj} if proj is not None else {}
    mesh = ax.pcolormesh(lons, lats, np.ma.masked_invalid(values),
                         cmap=cmap, norm=norm, shading="auto", **kw)

    n_low = _hatch_low_confidence(ax, df, proj)

    if stations is not None and not stations.empty:
        ax.scatter(stations["longitude"], stations["latitude"], s=18,
                   facecolor="none", edgecolor="black", linewidths=0.8,
                   label="CPCB station", **kw)

    cbar = fig.colorbar(mesh, ax=ax, orientation="vertical", shrink=0.78,
                        pad=0.03, ticks=[(lo + hi) / 2 for lo, hi, _ in AQI_CATEGORIES])
    cbar.ax.set_yticklabels([name for _, _, name in AQI_CATEGORIES], fontsize=8)
    cbar.set_label("AQI category", fontsize=9)

    valid = int(df["aqi_valid"].sum()) if "aqi_valid" in df.columns else 0
    caption = (NATIVE_NOTE.format(res=resolution) +
               f"\nValid AQI in {valid}/{len(df)} cells "
               f"({100 * valid / max(len(df), 1):.0f}%). "
               f"{n_low} cells marked low satellite coverage.")
    fig.text(0.5, 0.02, caption, ha="center", fontsize=7.5, color="#444444")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower left", fontsize=7, framealpha=0.9)

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"map_aqi_{pd.Timestamp(date).strftime('%Y%m%d')}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("AQI map written: %s", path)
    return path


def map_pollutant(df: pd.DataFrame, pollutant: str, outdir: Path, date: str,
                  bbox, resolution: float = 0.1) -> Path | None:
    """One continuous map per predicted pollutant, 2nd-98th percentile scale."""
    col = f"{pollutant}_pred"
    if col not in df.columns:
        return None
    lons, lats, values = _pivot(df, col)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        LOGGER.warning("%s is all NaN; skipping its map.", pollutant)
        return None
    vmin, vmax = np.percentile(finite, [2, 98])

    label = POLLUTANT_LABELS.get(pollutant, pollutant)
    fig, ax, proj = _base_axes(bbox, title=f"Predicted surface {label} - {date}")
    kw = {"transform": proj} if proj is not None else {}
    mesh = ax.pcolormesh(lons, lats, np.ma.masked_invalid(values),
                         cmap="YlOrRd", vmin=vmin, vmax=vmax,
                         shading="auto", **kw)
    _hatch_low_confidence(ax, df, proj)
    cbar = fig.colorbar(mesh, ax=ax, shrink=0.78, pad=0.03)
    cbar.set_label(label, fontsize=9)
    fig.text(0.5, 0.02, NATIVE_NOTE.format(res=resolution), ha="center",
             fontsize=7.5, color="#444444")

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"map_{pollutant}_{pd.Timestamp(date).strftime('%Y%m%d')}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("%s map written: %s", pollutant, path)
    return path


def map_dominant_pollutant(df: pd.DataFrame, outdir: Path, date: str,
                           bbox, resolution: float = 0.1) -> Path | None:
    """
    Which pollutant drives the AQI in each cell.

    Scientifically the most interesting map of the set: it shows where the
    AQI is PM-driven versus ozone-driven, which is a statement about
    chemistry and season rather than just concentration.
    """
    if "dominant_pollutant" not in df.columns:
        return None
    present = [p for p in df["dominant_pollutant"].dropna().unique()]
    if not present:
        LOGGER.warning("No dominant pollutant assigned; skipping that map.")
        return None
    order = [p for p in ("pm25", "pm10", "no2", "so2", "co", "o3") if p in present]
    codes = {p: i for i, p in enumerate(order)}
    df = df.copy()
    df["_code"] = df["dominant_pollutant"].map(codes)

    lons, lats, values = _pivot(df, "_code")
    palette = ["#8c2981", "#c1442e", "#e2a33c", "#4a9d5f", "#4a6fa5", "#6f42a5"]
    cmap = ListedColormap(palette[:len(order)])
    cmap.set_bad("#f2f2f2")

    fig, ax, proj = _base_axes(bbox, title=f"Dominant pollutant (AQI driver) - {date}")
    kw = {"transform": proj} if proj is not None else {}
    mesh = ax.pcolormesh(lons, lats, np.ma.masked_invalid(values), cmap=cmap,
                         vmin=-0.5, vmax=len(order) - 0.5, shading="auto", **kw)
    cbar = fig.colorbar(mesh, ax=ax, shrink=0.78, pad=0.03,
                        ticks=range(len(order)))
    cbar.ax.set_yticklabels([POLLUTANT_LABELS.get(p, p).split("  ")[0]
                             for p in order], fontsize=8)
    cbar.set_label("Pollutant with the highest sub-index", fontsize=9)
    fig.text(0.5, 0.02, NATIVE_NOTE.format(res=resolution), ha="center",
             fontsize=7.5, color="#444444")

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"map_dominant_{pd.Timestamp(date).strftime('%Y%m%d')}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Dominant-pollutant map written: %s", path)
    return path


def map_confidence(df: pd.DataFrame, outdir: Path, date: str, bbox,
                   resolution: float = 0.1) -> Path | None:
    """
    The data-availability layer, published as its own figure.

    Not an afterthought: this is the figure that makes the AQI map honest.
    """
    if "confidence" not in df.columns:
        return None
    lons, lats, values = _pivot(df, "confidence")
    fig, ax, proj = _base_axes(bbox, title=f"Satellite data availability - {date}")
    kw = {"transform": proj} if proj is not None else {}
    mesh = ax.pcolormesh(lons, lats, np.ma.masked_invalid(values),
                         cmap="Blues", vmin=0, vmax=1, shading="auto", **kw)
    cbar = fig.colorbar(mesh, ax=ax, shrink=0.78, pad=0.03)
    cbar.set_label("fraction of satellite inputs observed", fontsize=9)
    fig.text(0.5, 0.02,
             "Availability confidence, NOT a prediction interval. A genuine "
             "interval needs quantile regression or a model ensemble.",
             ha="center", fontsize=7.5, color="#444444")

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"map_confidence_{pd.Timestamp(date).strftime('%Y%m%d')}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Confidence map written: %s", path)
    return path


def make_all(predictions_csv: str | Path, outdir: str | Path,
             stations_csv: str | Path | None = None,
             resolution: float = 0.1) -> list[Path]:
    """Produce the full Objective 1 map set for one date."""
    df = pd.read_csv(predictions_csv)
    date = str(df["date"].iloc[0]) if "date" in df.columns else "unknown"
    bbox = (df["longitude"].min(), df["latitude"].min(),
            df["longitude"].max(), df["latitude"].max())
    outdir = Path(outdir)

    stations = None
    if stations_csv and Path(stations_csv).exists():
        stations = pd.read_csv(stations_csv)
        stations = stations[
            stations["longitude"].between(bbox[0], bbox[2])
            & stations["latitude"].between(bbox[1], bbox[3])]

    made: list[Path] = []
    for fn, args in [
        (map_aqi, (df, outdir, date, bbox, resolution, stations)),
        (map_dominant_pollutant, (df, outdir, date, bbox, resolution)),
        (map_confidence, (df, outdir, date, bbox, resolution)),
    ]:
        try:
            p = fn(*args)
            if p:
                made.append(p)
        except Exception as exc:                        # noqa: BLE001
            LOGGER.error("%s failed: %s", fn.__name__, exc)

    for pollutant in ("pm25", "pm10", "no2", "co", "o3", "so2"):
        try:
            p = map_pollutant(df, pollutant, outdir, date, bbox, resolution)
            if p:
                made.append(p)
        except Exception as exc:                        # noqa: BLE001
            LOGGER.error("map_pollutant(%s) failed: %s", pollutant, exc)

    LOGGER.info("Produced %d maps in %s", len(made), outdir)
    return made


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Make publication maps from grid predictions.")
    p.add_argument("--predictions", required=True)
    p.add_argument("--outdir", default="outputs/figures")
    p.add_argument("--stations", default="data/raw/cpcb/stations.csv")
    p.add_argument("--resolution", type=float, default=0.1)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")
    make_all(args.predictions, args.outdir, args.stations, args.resolution)
    return 0


if __name__ == "__main__":
    sys.exit(main())
