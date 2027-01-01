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
MAD_TO_SIGMA = 1.4826


def robust_threshold(values: np.ndarray, k: float = 3.0
                     ) -> tuple[float, float, float]:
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


def detect_clusters(hotspot_points: pd.DataFrame, eps_km: float = 50.0,
                    min_samples: int = 5, use_hdbscan: bool = False
                    ) -> pd.DataFrame:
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


def detect_persistent(ds: xr.Dataset, var: str = "hcho_anomaly",
                      k: float = 2.0, min_fraction: float = 0.5,
                      season: tuple[int, ...] | None = None) -> pd.DataFrame:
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


def detect_getis_ord(ds: xr.Dataset, var: str = "hcho_anomaly",
                     time_index: int = 0, k_neighbours: int = 8,
                     alpha: float = 0.05) -> pd.DataFrame:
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


def method_agreement(statistical: pd.DataFrame, clustered: pd.DataFrame,
                     persistent: pd.DataFrame,
                     round_to: int = 2) -> pd.DataFrame:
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
