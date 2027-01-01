"""
transport.py - Wind-based transport analysis and source vs downwind attribution.

PHASE 10 (second half), Objective 2. Task 13 of the brief.

THE QUESTION THIS MODULE ANSWERS, AND THE ONE IT CANNOT
-------------------------------------------------------
CAN answer: is HCHO systematically higher DOWNWIND of a fire region than
UPWIND of it, on the same days, after removing the seasonal cycle? That is a
testable, falsifiable statement, and the upwind side acts as its own control.

CANNOT answer: which specific fire produced which specific HCHO molecule.
That needs a Lagrangian trajectory model (HYSPLIT / FLEXPART) driven by
3-D winds, and the roadmap for it is in the docstring of
hysplit_roadmap() below. Nothing here should be written up as attribution.

THREE THINGS KEPT DISTINCT, AS THE BRIEF REQUIRES
-------------------------------------------------
  SOURCE-REGION ENHANCEMENT  high HCHO inside the burning region itself
  LOCAL PRODUCTION           high HCHO with no fire and no upwind fire -
                             urban/industrial VOCs or biogenic emission
  TRANSPORT                  an upwind-downwind asymmetry aligned with the
                             wind, with a plausible travel time

A SINGLE-LEVEL WIND IS AN APPROXIMATION
---------------------------------------
ERA5 10 m wind is the surface wind. A smoke plume is often transported in
the mixed layer or above it, where speed and direction differ, sometimes
sharply with a nocturnal jet. Using 10 m wind is standard for a first
analysis and is what this module does, but it biases the apparent travel
distance low, and that belongs in the limitations.

Input  : HCHO anomalies, ERA5, fire grid
Output : outputs/hcho/transport_*.csv, wind-overlay figures

Usage
-----
    python -m src.hcho_hotspots.transport \
        --anomalies data/intermediate/hcho_anomalies_monthly.nc \
        --era5-dir data/raw/meteorology/era5 \
        --fire-grid data/raw/fire/fire_grid_0.1deg_2023-10-01_2024-01-31.csv \
        --outdir outputs/hcho --figdir outputs/figures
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
import xarray as xr
from scipy import stats

LOGGER = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0088

# Fire source regions to run the upwind/downwind test around.
SOURCE_REGIONS = {
    "Punjab":  (73.8, 29.5, 76.9, 32.5),
    "Haryana": (74.5, 27.6, 77.6, 30.9),
}


def wind_components_to_bearing(u: float, v: float) -> tuple[float, float]:
    """
    (u, v) -> (speed, bearing the wind blows TOWARDS, degrees from north).

    Note the distinction from era5_process.wind_dir, which gives the
    METEOROLOGICAL direction the wind comes FROM. For transport you need
    where the air is GOING, which is the meteorological direction + 180.
    Confusing the two puts your downwind box upwind, which is the single
    easiest way to invert this entire analysis.
    """
    speed = float(np.hypot(u, v))
    bearing_to = (np.degrees(np.arctan2(u, v))) % 360.0
    return speed, float(bearing_to)


def offset_point(lat: float, lon: float, bearing_deg: float,
                 distance_km: float) -> tuple[float, float]:
    """
    Destination point given a start, a bearing and a great-circle distance.

    Standard spherical formula - correct at all latitudes, unlike adding
    degrees, which at 30 N would misplace an east-west offset by ~14%.
    """
    lat1, lon1 = np.radians(lat), np.radians(lon)
    theta = np.radians(bearing_deg)
    delta = distance_km / EARTH_RADIUS_KM

    lat2 = np.arcsin(np.sin(lat1) * np.cos(delta)
                     + np.cos(lat1) * np.sin(delta) * np.cos(theta))
    lon2 = lon1 + np.arctan2(np.sin(theta) * np.sin(delta) * np.cos(lat1),
                             np.cos(delta) - np.sin(lat1) * np.sin(lat2))
    return float(np.degrees(lat2)), float((np.degrees(lon2) + 540) % 360 - 180)


def upwind_downwind_composite(anomalies: xr.Dataset, met: xr.Dataset,
                              source_box: tuple, var: str = "hcho_anomaly",
                              distances_km=(100, 200, 300),
                              box_half_km: float = 75.0,
                              min_wind_speed: float = 1.0) -> pd.DataFrame:
    """
    Compare HCHO anomaly upwind and downwind of a source region, per period.

    For each period: take the area-mean wind over the source box, place
    sampling boxes at +/- distance ALONG the wind vector, and average the
    HCHO anomaly in each. The upwind box is the control: it experiences the
    same season, the same large-scale meteorology and the same instrument,
    and differs only in whether the source lies between it and the sampling
    point.

    Periods with wind below min_wind_speed are SKIPPED: with a near-calm
    mean wind the upwind and downwind boxes overlap and the test is
    meaningless rather than null.
    """
    lon_min, lat_min, lon_max, lat_max = source_box
    centre_lat = (lat_min + lat_max) / 2
    centre_lon = (lon_min + lon_max) / 2

    rows = []
    for t in pd.DatetimeIndex(anomalies["time"].values):
        try:
            mslice = met.sel(time=t, method="nearest")
        except Exception:                               # noqa: BLE001
            continue

        u = _box_mean(mslice.get("u10_daily"), lat_min, lat_max, lon_min, lon_max)
        v = _box_mean(mslice.get("v10_daily"), lat_min, lat_max, lon_min, lon_max)
        if not (np.isfinite(u) and np.isfinite(v)):
            continue
        speed, bearing_to = wind_components_to_bearing(u, v)
        if speed < min_wind_speed:
            LOGGER.debug("%s: mean wind %.2f m/s below %.1f; skipped (boxes "
                         "would overlap).", t.date(), speed, min_wind_speed)
            continue

        hcho = anomalies[var].sel(time=t)
        source_mean = _box_mean(hcho, lat_min, lat_max, lon_min, lon_max)

        for dist in distances_km:
            d_lat, d_lon = offset_point(centre_lat, centre_lon, bearing_to, dist)
            u_lat, u_lon = offset_point(centre_lat, centre_lon,
                                        (bearing_to + 180) % 360, dist)
            half_lat = box_half_km / 110.57
            half_lon = box_half_km / (111.32 * np.cos(np.radians(centre_lat)))

            down = _box_mean(hcho, d_lat - half_lat, d_lat + half_lat,
                             d_lon - half_lon, d_lon + half_lon)
            up = _box_mean(hcho, u_lat - half_lat, u_lat + half_lat,
                           u_lon - half_lon, u_lon + half_lon)

            # Travel time at the mean wind, for the physical plausibility check.
            travel_h = dist / (speed * 3.6) if speed > 0 else np.nan

            rows.append({
                "time": t, "distance_km": dist,
                "wind_speed_ms": round(speed, 2),
                "bearing_to_deg": round(bearing_to, 1),
                "travel_time_h": round(travel_h, 1),
                "source_anomaly": source_mean,
                "downwind_anomaly": down, "upwind_anomaly": up,
                "downwind_minus_upwind": (down - up
                                          if np.isfinite(down) and np.isfinite(up)
                                          else np.nan),
                "downwind_lat": round(d_lat, 3), "downwind_lon": round(d_lon, 3),
                "upwind_lat": round(u_lat, 3), "upwind_lon": round(u_lon, 3),
            })

    out = pd.DataFrame(rows)
    LOGGER.info("Upwind/downwind composite: %d (period, distance) records from "
                "%d periods with usable wind",
                len(out), out["time"].nunique() if not out.empty else 0)
    return out


def _box_mean(da, lat_min, lat_max, lon_min, lon_max) -> float:
    """Area mean over a box, tolerating descending latitude and absent vars."""
    if da is None:
        return float("nan")
    try:
        sub = da.sel(latitude=slice(lat_min, lat_max),
                     longitude=slice(lon_min, lon_max))
        if sub.sizes.get("latitude", 0) == 0:
            sub = da.sel(latitude=slice(lat_max, lat_min),
                         longitude=slice(lon_min, lon_max))
        return float(sub.mean(skipna=True))
    except Exception:                                   # noqa: BLE001
        return float("nan")


def test_transport_signal(composite: pd.DataFrame) -> pd.DataFrame:
    """
    Is the downwind-minus-upwind difference significantly positive?

    A PAIRED test is the right choice: each period contributes one upwind and
    one downwind value under the same season and synoptic state, so pairing
    removes exactly the between-period variance that would otherwise swamp
    the signal.

    Both a paired t-test and a Wilcoxon signed-rank test are reported. The
    Wilcoxon makes no normality assumption, which matters at the small n
    typical of monthly composites, and if the two disagree, trust the
    Wilcoxon and say so.
    """
    rows = []
    for dist, grp in composite.groupby("distance_km"):
        diff = grp["downwind_minus_upwind"].replace(
            [np.inf, -np.inf], np.nan).dropna()
        if len(diff) < 5:
            rows.append({"distance_km": dist, "n": len(diff),
                         "note": "too few periods for a test"})
            continue

        t_stat, p_t = stats.ttest_1samp(diff, 0.0)
        try:
            w_stat, p_w = stats.wilcoxon(diff)
        except ValueError:
            w_stat, p_w = np.nan, np.nan

        mean_diff = float(diff.mean())
        effect = mean_diff / diff.std(ddof=1) if diff.std(ddof=1) > 0 else np.nan

        rows.append({
            "distance_km": dist, "n": len(diff),
            "mean_difference": round(mean_diff, 4),
            "median_difference": round(float(diff.median()), 4),
            "cohens_d": round(float(effect), 3) if np.isfinite(effect) else np.nan,
            "t_statistic": round(float(t_stat), 3), "p_ttest": float(p_t),
            "p_wilcoxon": float(p_w) if np.isfinite(p_w) else np.nan,
            "mean_travel_time_h": round(float(grp["travel_time_h"].mean()), 1),
            "verdict": _verdict(mean_diff, p_w if np.isfinite(p_w) else p_t),
        })

    out = pd.DataFrame(rows)
    for _, r in out.iterrows():
        if "verdict" in r and pd.notna(r.get("verdict")):
            LOGGER.info("  %4.0f km: mean difference %+.4g, p=%.3g, n=%d -> %s",
                        r["distance_km"], r["mean_difference"],
                        r.get("p_wilcoxon") or r.get("p_ttest"), r["n"],
                        r["verdict"])
    return out


def _verdict(mean_diff: float, p: float) -> str:
    if not np.isfinite(p):
        return "not testable"
    if p >= 0.05:
        return "no significant asymmetry"
    return ("downwind enhanced (consistent with transport)" if mean_diff > 0
            else "downwind DEPLETED - inconsistent with transport from this source")


def classify_enhancement(anomalies: xr.Dataset, fire_grid: pd.DataFrame,
                         met: xr.Dataset | None, var: str = "hcho_anomaly",
                         k_mad: float = 2.5,
                         upwind_search_km: float = 250.0) -> pd.DataFrame:
    """
    Classify each flagged cell as SOURCE, TRANSPORT or LOCAL.

    The decision rule, applied per cell-period:
      fire inside the cell's own neighbourhood        -> SOURCE
      no local fire, but fire upwind within range     -> TRANSPORT (candidate)
      no local fire and no upwind fire                -> LOCAL

    'TRANSPORT (candidate)' is deliberately hedged. Finding fire upwind is
    consistent with transport but does not establish it: the travel time
    must also be plausible and the intervening cells should show a gradient.
    Only a trajectory model can go further, which is why the label keeps the
    word candidate.
    """
    from src.hcho_hotspots.hotspot_detect import detect_statistical

    flagged = detect_statistical(anomalies, var, k=k_mad)
    if flagged.empty:
        LOGGER.warning("No flagged cells to classify.")
        return flagged

    fire = fire_grid.copy()
    fire["date"] = pd.to_datetime(fire["date"], errors="coerce")
    fire = fire.dropna(subset=["date"])

    rows = []
    for t, grp in flagged.groupby("time"):
        window = fire[(fire["date"] >= t - pd.Timedelta(days=3))
                      & (fire["date"] <= t + pd.Timedelta(days=3))]
        mslice = None
        if met is not None:
            try:
                mslice = met.sel(time=t, method="nearest")
            except Exception:                           # noqa: BLE001
                mslice = None

        for _, cell in grp.iterrows():
            lat, lon = cell["latitude"], cell["longitude"]

            local_fire = 0.0
            if not window.empty:
                near = window[
                    (np.abs(window["latitude"] - lat) < 0.6)
                    & (np.abs(window["longitude"] - lon) < 0.6)]
                local_fire = float(near["fire_count"].sum())

            upwind_fire, bearing_from = 0.0, np.nan
            if mslice is not None and not window.empty:
                u = _box_mean(mslice.get("u10_daily"), lat - 0.5, lat + 0.5,
                              lon - 0.5, lon + 0.5)
                v = _box_mean(mslice.get("v10_daily"), lat - 0.5, lat + 0.5,
                              lon - 0.5, lon + 0.5)
                if np.isfinite(u) and np.isfinite(v):
                    _speed, bearing_to = wind_components_to_bearing(u, v)
                    bearing_from = (bearing_to + 180) % 360
                    for dist in (75, 150, 225):
                        if dist > upwind_search_km:
                            break
                        ulat, ulon = offset_point(lat, lon, bearing_from, dist)
                        near_up = window[
                            (np.abs(window["latitude"] - ulat) < 0.7)
                            & (np.abs(window["longitude"] - ulon) < 0.7)]
                        upwind_fire += float(near_up["fire_count"].sum())

            if local_fire > 0:
                label = "SOURCE"
            elif upwind_fire > 0:
                label = "TRANSPORT (candidate)"
            else:
                label = "LOCAL"

            rows.append({
                "time": t, "latitude": lat, "longitude": lon,
                "anomaly": cell["value"], "exceedance": cell["exceedance"],
                "local_fire_count": local_fire,
                "upwind_fire_count": upwind_fire,
                "upwind_bearing_deg": (round(bearing_from, 1)
                                       if np.isfinite(bearing_from) else np.nan),
                "classification": label,
            })

    out = pd.DataFrame(rows)
    counts = out["classification"].value_counts().to_dict()
    LOGGER.info("Enhancement classification: %s", counts)
    LOGGER.info("'TRANSPORT (candidate)' means fire was found upwind - "
                "consistent with transport, NOT established. A trajectory "
                "model is needed to go further.")
    return out


def plot_wind_over_hcho(anomalies: xr.Dataset, met: xr.Dataset, time_index: int,
                        outdir: Path, var: str = "hcho_anomaly",
                        stride: int = 4) -> Path | None:
    """
    HCHO anomaly map with ERA5 wind vectors overlaid.

    The key figure of Phase 10: it lets a reader see for themselves whether
    the plume geometry follows the wind. The quiver is subsampled by stride
    so the arrows remain readable instead of forming a black mat.
    """
    t = pd.Timestamp(anomalies["time"].values[time_index])
    hcho = anomalies[var].isel(time=time_index)
    try:
        mslice = met.sel(time=t, method="nearest")
    except Exception as exc:                            # noqa: BLE001
        LOGGER.error("No meteorology near %s: %s", t, exc)
        return None

    fig, ax = plt.subplots(figsize=(10, 8))
    lons, lats = hcho["longitude"].values, hcho["latitude"].values
    mesh = ax.pcolormesh(lons, lats, np.ma.masked_invalid(hcho.values),
                         cmap="RdYlBu_r", shading="auto")
    cbar = fig.colorbar(mesh, ax=ax, shrink=0.8)
    cbar.set_label("HCHO anomaly (molec cm$^{-2}$)", fontsize=9)

    if "u10_daily" in mslice and "v10_daily" in mslice:
        u = mslice["u10_daily"]
        v = mslice["v10_daily"]
        mlons, mlats = u["longitude"].values, u["latitude"].values
        lon_mesh, lat_mesh = np.meshgrid(mlons, mlats)
        s = slice(None, None, stride)
        ax.quiver(lon_mesh[s, s], lat_mesh[s, s],
                  u.values[s, s], v.values[s, s],
                  scale=120, width=0.0025, color="#222222", alpha=0.75)
        ax.text(0.99, 0.01, "arrows: ERA5 10 m wind (surface; plume may be "
                            "transported aloft)", transform=ax.transAxes,
                ha="right", fontsize=7, color="#333333")

    ax.set_xlabel("Longitude (degrees east)")
    ax.set_ylabel("Latitude (degrees north)")
    ax.set_title(f"HCHO anomaly and surface wind - {t.date()}")
    fig.tight_layout()

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"fig_hcho_wind_{t.strftime('%Y%m%d')}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Wind-overlay figure written: %s", path)
    return path


def hysplit_roadmap() -> str:
    """
    Optional advanced extension, as the brief asks: NOT a mandatory step.

    Returned as text so it can be dropped straight into the report's
    'future work' section.
    """
    return """
HYSPLIT BACK-TRAJECTORY EXTENSION (optional, Phase 10+)

Why it would help
  The upwind/downwind composite in this module uses a single-level surface
  wind and a straight-line offset. A Lagrangian model integrates the full
  3-D, time-varying wind field, so it follows curved paths, handles vertical
  shear and a nocturnal jet, and gives a travel time rather than assuming one.
  That turns 'fire was upwind' into 'this air mass passed over the fire
  region N hours ago', which is the step from association to attribution.

Roadmap
  1. Install HYSPLIT (NOAA ARL, free for non-commercial research) or use
     the Python wrapper PySPLIT.
  2. Obtain GDAS or ERA5 meteorological files in the format HYSPLIT expects.
  3. For each confirmed hotspot cell-day, run 48-72 h BACK trajectories
     from 3 release heights (e.g. 100, 500, 1500 m) to span the mixed layer.
  4. Overlay the trajectory ensemble on the VIIRS fire map and count how
     many trajectories pass within 50 km of an active fire.
  5. Report the fraction of trajectories intersecting fire as the
     attribution metric, with the release-height spread as its uncertainty.

What it still cannot do
  Trajectories carry no chemistry. HCHO is partly SECONDARY, formed from VOC
  oxidation over hours, so a trajectory shows where the air came from, not
  how much HCHO was produced en route. Quantitative source apportionment
  needs a chemical transport model (WRF-Chem, GEOS-Chem), which is a
  different project.
"""


def run_all(anomalies_nc, era5_dir, fire_grid_csv, outdir, figdir,
            var: str = "hcho_anomaly") -> dict:
    """Full Phase 10 transport analysis."""
    from src.hcho_hotspots.fire_hcho_stats import _load_met

    outdir, figdir = Path(outdir), Path(figdir)
    outdir.mkdir(parents=True, exist_ok=True)

    anomalies = xr.open_dataset(anomalies_nc)
    if var not in anomalies:
        var = list(anomalies.data_vars)[0]
    met = _load_met(era5_dir)
    fire = pd.read_csv(fire_grid_csv)

    if met is None:
        LOGGER.error("No meteorology; transport analysis cannot run. "
                     "Download ERA5 first.")
        return {}

    summary: dict = {}
    for name, box in SOURCE_REGIONS.items():
        LOGGER.info("=" * 60)
        LOGGER.info("TRANSPORT TEST around %s", name)
        comp = upwind_downwind_composite(anomalies, met, box, var)
        if comp.empty:
            LOGGER.warning("%s: no periods with usable wind.", name)
            continue
        comp.to_csv(outdir / f"transport_composite_{name}.csv", index=False)
        tests = test_transport_signal(comp)
        tests.to_csv(outdir / f"transport_tests_{name}.csv", index=False)
        summary[name] = tests.to_dict("records")

    classified = classify_enhancement(anomalies, fire, met, var)
    if not classified.empty:
        classified.to_csv(outdir / "transport_classification.csv", index=False)
        summary["classification"] = classified["classification"].value_counts().to_dict()

    for idx in range(min(3, anomalies.sizes["time"])):
        try:
            plot_wind_over_hcho(anomalies, met, idx, figdir, var)
        except Exception as exc:                        # noqa: BLE001
            LOGGER.error("Wind figure %d failed: %s", idx, exc)

    (outdir / "hysplit_roadmap.txt").write_text(hysplit_roadmap())
    LOGGER.info("Transport analysis written to %s", outdir)
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="HCHO transport analysis.")
    p.add_argument("--anomalies", required=True)
    p.add_argument("--era5-dir", default="data/raw/meteorology/era5")
    p.add_argument("--fire-grid", required=True)
    p.add_argument("--outdir", default="outputs/hcho")
    p.add_argument("--figdir", default="outputs/figures")
    p.add_argument("--var", default="hcho_anomaly")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")
    run_all(args.anomalies, args.era5_dir, args.fire_grid, args.outdir,
            args.figdir, args.var)
    return 0


if __name__ == "__main__":
    sys.exit(main())
