"""
hotspot_detect.py - Three independent HCHO hotspot detection methods.

PHASE 9, Objective 2. There is no ground truth, so validation is
METHODOLOGICAL: if three methods resting on different assumptions agree on
the same regions, and those regions align with known burning geography, the
result is credible. WHERE THEY DISAGREE IS ITSELF THE FINDING, and the
disagreement map is as publishable as the agreement map.

THE DISCIPLINE THAT REPLACES A TEST SET
---------------------------------------
Every threshold is chosen BEFORE looking at whether it gives a pretty
answer, and every result is reported with its sensitivity to that choice.
threshold_sensitivity() exists so that is not optional.

THE THREE METHODS
-----------------
1. ROBUST STATISTICAL THRESHOLD (median + k*MAD)
   Assumption: hotspots are a minority, so a robust centre and spread
   describe the background.
   Why MAD and not mean + k*sigma: the mean and standard deviation are
   themselves inflated by the hotspots you are trying to find. The MAD is
   not. For a normal distribution sigma ~ 1.4826 * MAD, so k is comparable
   to a sigma multiple.

2. SPATIAL CLUSTERING (DBSCAN / HDBSCAN)
   Assumption: a real hotspot is spatially CONTIGUOUS, not a scatter of
   isolated pixels. This is the method that rejects salt-and-pepper
   retrieval noise, which method 1 cannot.
   Needs: a distance metric in physical units, so coordinates are projected
   to a sphere and eps is given in km rather than degrees.

3. PERSISTENCE
   Assumption: a source region exceeds its threshold REPEATEDLY, while a
   transported plume or a noise excursion does not.
   This is the method that separates a source from a one-off event, and it
   is the only one of the three that uses the time dimension.

A fourth method, Getis-Ord Gi*, is provided when a spatial-statistics stack
is available: it gives a formal significance test for local clustering
rather than a threshold.

WHICH INPUT TO USE - THIS MATTERS MORE THAN THE THRESHOLD
---------------------------------------------------------
Use the SPATIAL anomaly (hcho_spatial_anomalies_<freq>.nc), not the temporal
one. A recurring seasonal source is absorbed into its own temporal
climatology: Punjab burns every October, so October's baseline over Punjab
already contains the burning and the temporal anomaly there is ~0. Verified
against synthetic data with a known embedded hotspot:

    input to detection          cells inside the true burning box
    temporal anomaly                              4%
    spatial anomaly                              86%  (statistical)
                                                100%  (after clustering)

Input  : data/intermediate/hcho_spatial_anomalies_<freq>.nc  <-- preferred
Output : outputs/hcho/hotspots_<method>.csv, agreement map, sensitivity table

Usage
-----
    python -m src.hcho_hotspots.hotspot_detect \
        --anomalies data/intermediate/hcho_anomalies_monthly.nc \
        --outdir outputs/hcho --k-mad 3.0 --eps-km 50
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

LOGGER = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0088
MAD_TO_SIGMA = 1.4826          # sigma = 1.4826 * MAD for a normal distribution


# =====================================================================
# Method 1: robust statistical threshold
# =====================================================================
def robust_threshold(values: np.ndarray, k: float = 3.0
                     ) -> tuple[float, float, float]:
    """
    Robust centre and spread: (threshold, median, MAD-derived sigma).

        MAD   = median(|x - median(x)|)
        sigma ~ 1.4826 * MAD
        thresh = median + k * sigma

    Using the mean and standard deviation here would be circular: both are
    inflated by the very hotspots being detected, which raises the threshold
    and hides them. The median and MAD are resistant to up to 50%
    contamination.
    """
    finite = values[np.isfinite(values)]
    if finite.size < 20:
        return float("nan"), float("nan"), float("nan")
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    sigma = MAD_TO_SIGMA * mad
    return median + k * sigma, median, sigma


def detect_statistical(ds: xr.Dataset, var: str = "hcho_anomaly",
                       k: float = 3.0, percentile: float | None = None,
                       per_period: bool = True) -> pd.DataFrame:
    """
    Flag cells exceeding a robust threshold.

    per_period=True computes the threshold WITHIN each time slice, which
    answers "unusually high for this month". per_period=False uses one
    global threshold, which answers "unusually high overall" and will flag
    an entire burning season rather than its hotspots. The first is almost
    always what you want.

    percentile, if given, overrides the MAD rule with a simple percentile
    threshold - kept as the sensitivity comparison, since reviewers ask.
    """
    rows = []
    for t in ds["time"].values:
        slab = ds[var].sel(time=t)
        values = slab.values
        if percentile is not None:
            finite = values[np.isfinite(values)]
            if finite.size < 20:
                continue
            thresh = float(np.percentile(finite, percentile))
            median, sigma = float(np.median(finite)), float("nan")
        else:
            thresh, median, sigma = robust_threshold(values, k)
        if not np.isfinite(thresh):
            continue

        mask = values > thresh
        lats = slab["latitude"].values
        lons = slab["longitude"].values
        lat_mesh, lon_mesh = np.meshgrid(lats, lons, indexing="ij")
        idx = np.where(mask & np.isfinite(values))

        for i, j in zip(*idx):
            rows.append({
                "time": pd.Timestamp(t), "latitude": float(lat_mesh[i, j]),
                "longitude": float(lon_mesh[i, j]), "value": float(values[i, j]),
                "threshold": thresh, "median": median, "sigma": sigma,
                "exceedance": float(values[i, j] - thresh),
                "method": "statistical",
            })

    out = pd.DataFrame(rows)
    LOGGER.info("Method 1 (robust threshold, k=%.1f%s): %d hotspot cell-periods "
                "across %d periods", k,
                f", percentile={percentile}" if percentile else "",
                len(out), out["time"].nunique() if not out.empty else 0)
    return out


# =====================================================================
# Method 2: spatial clustering
# =====================================================================
def detect_clusters(hotspot_points: pd.DataFrame, eps_km: float = 50.0,
                    min_samples: int = 5, use_hdbscan: bool = False
                    ) -> pd.DataFrame:
    """
    Cluster flagged cells into spatially contiguous hotspots.

    Takes the output of detect_statistical and asks which flagged cells form
    coherent regions. Isolated flagged cells become label -1 (noise) and are
    rejected: a single anomalous pixel surrounded by normal ones is retrieval
    noise, not a hotspot. This is the check method 1 cannot perform.

    eps is given in KILOMETRES and converted to radians for the haversine
    metric, so the neighbourhood is physically meaningful rather than
    distorted by latitude. At 30 N, one degree of longitude is ~96 km while
    one of latitude is ~111 km; a degree-based eps would make the
    neighbourhood 14% narrower than it is tall.

    HDBSCAN additionally handles clusters of VARYING density, which matters
    because a dense Punjab hotspot and a diffuse central-India one are not
    well served by a single eps.
    """
    if hotspot_points.empty:
        LOGGER.warning("No hotspot points to cluster.")
        return hotspot_points.assign(cluster=pd.Series(dtype=int))

    out_frames = []
    for t, grp in hotspot_points.groupby("time"):
        coords = np.radians(grp[["latitude", "longitude"]].values)
        if len(grp) < min_samples:
            grp = grp.copy()
            grp["cluster"] = -1
            out_frames.append(grp)
            continue

        labels = None
        if use_hdbscan:
            try:
                import hdbscan
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=max(min_samples, 5),
                    metric="haversine", allow_single_cluster=True)
                labels = clusterer.fit_predict(coords)
            except ImportError:
                LOGGER.info("hdbscan not installed; falling back to DBSCAN.")

        if labels is None:
            from sklearn.cluster import DBSCAN
            eps_rad = eps_km / EARTH_RADIUS_KM
            labels = DBSCAN(eps=eps_rad, min_samples=min_samples,
                            metric="haversine").fit_predict(coords)

        grp = grp.copy()
        grp["cluster"] = labels
        out_frames.append(grp)

    out = pd.concat(out_frames, ignore_index=True)
    out["method"] = "clustering"
    n_clusters = int(out.loc[out["cluster"] >= 0]
                     .groupby("time")["cluster"].nunique().sum())
    n_noise = int((out["cluster"] == -1).sum())
    LOGGER.info("Method 2 (%s, eps=%.0f km, min_samples=%d): %d cluster(s) "
                "found, %d/%d points rejected as spatial noise (%.1f%%)",
                "HDBSCAN" if use_hdbscan else "DBSCAN", eps_km, min_samples,
                n_clusters, n_noise, len(out), 100 * n_noise / max(len(out), 1))
    return out


def cluster_summary(clustered: pd.DataFrame) -> pd.DataFrame:
    """One row per (period, cluster): centroid, extent, mean exceedance."""
    valid = clustered[clustered["cluster"] >= 0]
    if valid.empty:
        return pd.DataFrame()
    rows = []
    for (t, c), grp in valid.groupby(["time", "cluster"]):
        rows.append({
            "time": t, "cluster": int(c), "n_cells": len(grp),
            "centroid_lat": grp["latitude"].mean(),
            "centroid_lon": grp["longitude"].mean(),
            "lat_min": grp["latitude"].min(), "lat_max": grp["latitude"].max(),
            "lon_min": grp["longitude"].min(), "lon_max": grp["longitude"].max(),
            "mean_value": grp["value"].mean(),
            "max_value": grp["value"].max(),
            "mean_exceedance": grp["exceedance"].mean(),
        })
    out = pd.DataFrame(rows).sort_values(
        ["time", "mean_exceedance"], ascending=[True, False])
    LOGGER.info("Cluster summary: %d (period, cluster) records", len(out))
    return out


# =====================================================================
# Method 3: persistence
# =====================================================================
def detect_persistent(ds: xr.Dataset, var: str = "hcho_anomaly",
                      k: float = 2.0, min_fraction: float = 0.5,
                      season: tuple[int, ...] | None = None) -> pd.DataFrame:
    """
    Cells that exceed their threshold in a large FRACTION of periods.

    This is the only method that uses time, and it is what distinguishes a
    SOURCE region from a transported plume: a source exceeds repeatedly,
    whereas a plume appears once and moves.

    Note the lower default k (2.0 rather than 3.0). Persistence is itself a
    strong filter, so demanding a 3-sigma excursion on top of 'most periods'
    would select almost nothing. The two parameters trade off, which is
    exactly why threshold_sensitivity() reports the pair.

    season: restrict to those calendar months, e.g. (10, 11) for the
    post-monsoon burning window.
    """
    data = ds[var]
    if season:
        months = pd.DatetimeIndex(data["time"].values).month
        keep = np.isin(months, season)
        if not keep.any():
            LOGGER.warning("No periods in season %s", season)
            return pd.DataFrame()
        data = data.isel(time=np.flatnonzero(keep))

    n_periods = data.sizes["time"]
    if n_periods < 3:
        LOGGER.warning("Only %d period(s); persistence is not meaningful "
                       "below about 6. Treat the result as indicative.", n_periods)

    exceed = xr.zeros_like(data, dtype=float)
    thresholds = []
    for i, t in enumerate(data["time"].values):
        slab = data.isel(time=i)
        thresh, _median, _sigma = robust_threshold(slab.values, k)
        thresholds.append(thresh)
        if np.isfinite(thresh):
            exceed[i, ...] = (slab > thresh).astype(float).where(
                np.isfinite(slab), np.nan)

    count = exceed.sum(dim="time", skipna=True)
    observed = np.isfinite(data).sum(dim="time")
    fraction = (count / observed.where(observed > 0)).rename("exceed_fraction")

    mask = fraction >= min_fraction
    lats = data["latitude"].values
    lons = data["longitude"].values
    lat_mesh, lon_mesh = np.meshgrid(lats, lons, indexing="ij")
    idx = np.where(mask.values & np.isfinite(fraction.values))

    rows = [{
        "latitude": float(lat_mesh[i, j]), "longitude": float(lon_mesh[i, j]),
        "exceed_fraction": float(fraction.values[i, j]),
        "n_exceed": float(count.values[i, j]),
        "n_observed": float(observed.values[i, j]),
        "mean_value": float(data.values[:, i, j][np.isfinite(data.values[:, i, j])].mean())
        if np.isfinite(data.values[:, i, j]).any() else np.nan,
        "method": "persistence",
    } for i, j in zip(*idx)]

    out = pd.DataFrame(rows)
    LOGGER.info("Method 3 (persistence, k=%.1f, min_fraction=%.2f, %d periods): "
                "%d persistent cell(s)", k, min_fraction, n_periods, len(out))
    return out


# =====================================================================
# Method 4 (optional): Getis-Ord Gi*
# =====================================================================
def detect_getis_ord(ds: xr.Dataset, var: str = "hcho_anomaly",
                     time_index: int = 0, k_neighbours: int = 8,
                     alpha: float = 0.05) -> pd.DataFrame:
    """
    Getis-Ord Gi* local clustering statistic, with a significance test.

    Unlike the three methods above, this does not need a threshold: it tests
    whether each cell's neighbourhood sum is higher than chance under spatial
    randomness, giving a z-score and a p-value. Requires libpysal/esda.

    Worth running because a reviewer may ask for a formal test rather than a
    threshold. Reported as a supporting method, not the primary one, because
    it needs a spatial weights choice that is itself a judgement call.
    """
    try:
        from esda.getisord import G_Local
        from libpysal.weights import KNN
    except ImportError:
        LOGGER.info("libpysal/esda not installed; skipping Getis-Ord. "
                    "pip install libpysal esda")
        return pd.DataFrame()

    slab = ds[var].isel(time=time_index)
    lats, lons = slab["latitude"].values, slab["longitude"].values
    lat_mesh, lon_mesh = np.meshgrid(lats, lons, indexing="ij")
    flat = slab.values.ravel()
    finite = np.isfinite(flat)
    if finite.sum() < 50:
        LOGGER.warning("Too few finite cells for Getis-Ord.")
        return pd.DataFrame()

    coords = np.column_stack([lon_mesh.ravel()[finite], lat_mesh.ravel()[finite]])
    values = flat[finite]

    w = KNN.from_array(coords, k=k_neighbours)
    w.transform = "r"
    gi = G_Local(values, w, star=True)

    out = pd.DataFrame({
        "latitude": coords[:, 1], "longitude": coords[:, 0], "value": values,
        "gi_z": gi.Zs, "gi_p": gi.p_sim,
        "method": "getis_ord",
    })
    out["hotspot"] = (out["gi_p"] < alpha) & (out["gi_z"] > 0)
    LOGGER.info("Method 4 (Getis-Ord Gi*, k=%d, alpha=%.2f): %d significant "
                "hotspot cell(s) of %d", k_neighbours, alpha,
                int(out["hotspot"].sum()), len(out))
    return out


# =====================================================================
# Intercomparison and sensitivity
# =====================================================================
def method_agreement(statistical: pd.DataFrame, clustered: pd.DataFrame,
                     persistent: pd.DataFrame,
                     round_to: int = 2) -> pd.DataFrame:
    """
    Per-cell agreement across the three methods.

    Builds a cell-level table with one boolean per method plus n_methods.
    Cells flagged by all three are the defensible hotspots; cells flagged by
    one are candidates. The DISAGREEMENT is a result in its own right:
    statistical-only cells are likely noise, persistence-only cells are
    chronic moderate sources rather than extreme events.
    """
    def key(df: pd.DataFrame) -> set:
        if df.empty:
            return set()
        return set(zip(df["latitude"].round(round_to),
                       df["longitude"].round(round_to)))

    stat_cells = key(statistical)
    clust_cells = key(clustered[clustered["cluster"] >= 0]
                      if "cluster" in clustered.columns else clustered)
    pers_cells = key(persistent)

    all_cells = stat_cells | clust_cells | pers_cells
    if not all_cells:
        LOGGER.warning("No cells flagged by any method.")
        return pd.DataFrame()

    rows = [{
        "latitude": lat, "longitude": lon,
        "statistical": (lat, lon) in stat_cells,
        "clustering": (lat, lon) in clust_cells,
        "persistence": (lat, lon) in pers_cells,
    } for lat, lon in sorted(all_cells)]

    out = pd.DataFrame(rows)
    out["n_methods"] = out[["statistical", "clustering", "persistence"]].sum(axis=1)
    out["confidence"] = pd.cut(out["n_methods"], bins=[0, 1, 2, 3],
                               labels=["candidate", "probable", "confirmed"])

    counts = out["n_methods"].value_counts().sort_index()
    LOGGER.info("Method agreement over %d cells: %s",
                len(out), {f"{k} method(s)": int(v) for k, v in counts.items()})
    LOGGER.info("Confirmed (all 3): %d cells. Candidates (1 only): %d - "
                "statistical-only cells are likely retrieval noise, "
                "persistence-only cells are chronic moderate sources.",
                int((out["n_methods"] == 3).sum()),
                int((out["n_methods"] == 1).sum()))
    return out


def threshold_sensitivity(ds: xr.Dataset, var: str = "hcho_anomaly",
                          k_values=(2.0, 2.5, 3.0, 3.5, 4.0),
                          percentiles=(90, 95, 97.5, 99),
                          fractions=(0.3, 0.5, 0.7)) -> pd.DataFrame:
    """
    How the hotspot count varies with every threshold choice.

    Without a test set, this table IS the validation: it shows a reviewer
    that the conclusions do not depend on an arbitrary parameter. A result
    that survives k = 2.0 through 4.0 is robust; one that appears only at
    k = 2.0 is not a finding.

    Run this BEFORE deciding which threshold to report, and publish the
    table alongside the maps.
    """
    rows = []
    for k in k_values:
        stat = detect_statistical(ds, var, k=k)
        rows.append({"method": "statistical", "parameter": f"k={k}",
                     "n_cells": len(stat),
                     "n_periods": stat["time"].nunique() if not stat.empty else 0})
    for pct in percentiles:
        stat = detect_statistical(ds, var, percentile=pct)
        rows.append({"method": "statistical", "parameter": f"p{pct}",
                     "n_cells": len(stat),
                     "n_periods": stat["time"].nunique() if not stat.empty else 0})
    for frac in fractions:
        pers = detect_persistent(ds, var, k=2.0, min_fraction=frac)
        rows.append({"method": "persistence", "parameter": f"frac={frac}",
                     "n_cells": len(pers), "n_periods": np.nan})

    out = pd.DataFrame(rows)
    LOGGER.info("Sensitivity table: %d parameter settings tested", len(out))
    return out


def run_all(anomalies_nc: str | Path, outdir: str | Path,
            var: str = "hcho_anomaly", k_mad: float = 3.0,
            eps_km: float = 50.0, min_samples: int = 5,
            min_fraction: float = 0.5, use_hdbscan: bool = False,
            burning_season=(10, 11)) -> dict:
    """Run all methods, write every table, return a summary."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ds = xr.open_dataset(anomalies_nc)
    if var not in ds:
        for alt in ("hcho_spatial_anomaly", "hcho_anomaly"):
            if alt in ds:
                break
        else:
            alt = list(ds.data_vars)[0]
        LOGGER.warning("'%s' absent; using '%s'.%s", var, alt,
                       "  NOTE: the temporal anomaly absorbs recurring sources "
                       "into their own climatology, so detection on it will "
                       "miss a seasonal burning hotspot. Prefer the spatial "
                       "anomaly." if alt == "hcho_anomaly" else "")
        var = alt

    LOGGER.info("=" * 60)
    LOGGER.info("HOTSPOT DETECTION - three independent methods")
    LOGGER.info("=" * 60)

    stat = detect_statistical(ds, var, k=k_mad)
    stat.to_csv(outdir / "hotspots_statistical.csv", index=False)

    clust = detect_clusters(stat, eps_km, min_samples, use_hdbscan)
    clust.to_csv(outdir / "hotspots_clustered.csv", index=False)
    summary = cluster_summary(clust)
    if not summary.empty:
        summary.to_csv(outdir / "hotspots_cluster_summary.csv", index=False)

    pers = detect_persistent(ds, var, k=2.0, min_fraction=min_fraction)
    pers.to_csv(outdir / "hotspots_persistent.csv", index=False)

    pers_season = detect_persistent(ds, var, k=2.0, min_fraction=min_fraction,
                                    season=burning_season)
    if not pers_season.empty:
        pers_season.to_csv(outdir / "hotspots_persistent_burning_season.csv",
                           index=False)

    getis = detect_getis_ord(ds, var)
    if not getis.empty:
        getis.to_csv(outdir / "hotspots_getis_ord.csv", index=False)

    agreement = method_agreement(stat, clust, pers)
    if not agreement.empty:
        agreement.to_csv(outdir / "hotspots_agreement.csv", index=False)

    sens = threshold_sensitivity(ds, var)
    sens.to_csv(outdir / "hotspots_threshold_sensitivity.csv", index=False)

    LOGGER.info("All hotspot tables written to %s", outdir)
    return {
        "n_statistical": len(stat),
        "n_clustered": int((clust["cluster"] >= 0).sum()) if not clust.empty else 0,
        "n_persistent": len(pers),
        "n_confirmed": int((agreement["n_methods"] == 3).sum())
        if not agreement.empty else 0,
        "n_clusters": len(summary),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Detect HCHO hotspots by three methods.")
    p.add_argument("--anomalies", required=True)
    p.add_argument("--var", default="hcho_spatial_anomaly",
                   help="Prefer the SPATIAL anomaly; the temporal one "
                        "absorbs recurring sources into its climatology.")
    p.add_argument("--outdir", default="outputs/hcho")
    p.add_argument("--k-mad", type=float, default=3.0)
    p.add_argument("--eps-km", type=float, default=50.0)
    p.add_argument("--min-samples", type=int, default=5)
    p.add_argument("--min-fraction", type=float, default=0.5)
    p.add_argument("--hdbscan", action="store_true")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    summary = run_all(args.anomalies, args.outdir, args.var, args.k_mad,
                      args.eps_km, args.min_samples, args.min_fraction,
                      args.hdbscan)
    print("\nHOTSPOT SUMMARY")
    for key, value in summary.items():
        print(f"  {key:<16} {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
