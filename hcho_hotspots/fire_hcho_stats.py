from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

LOGGER = logging.getLogger(__name__)

REGIONS = {
    "Punjab":        (73.8, 29.5, 76.9, 32.5),
    "Haryana":       (74.5, 27.6, 77.6, 30.9),
    "Delhi_NCR":     (76.8, 28.2, 77.6, 28.9),
    "Central_IGP":   (79.0, 25.0, 84.0, 28.0),
    "Eastern_IGP":   (84.0, 24.0, 88.5, 27.0),
    "Central_India": (75.0, 21.0, 82.0, 24.5),
    "Reference_Thar": (70.0, 25.0, 73.0, 28.0),
}


def lag1_autocorrelation(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 4:
        return 0.0
    x = x - x.mean()
    denom = float((x * x).sum())
    if denom == 0:
        return 0.0
    return float((x[:-1] * x[1:]).sum() / denom)


def effective_sample_size(x: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 6:
        return n, 0.0, 0.0
    r1x = lag1_autocorrelation(x[ok])
    r1y = lag1_autocorrelation(y[ok])
    product = r1x * r1y
    n_eff = n * (1 - product) / (1 + product) if (1 + product) != 0 else n
    return n, float(np.clip(n_eff, 3, n)), product


def adjusted_p_value(r: float, n_eff: float) -> float:
    if not np.isfinite(r) or n_eff <= 3 or abs(r) >= 1:
        return float("nan")
    t = r * np.sqrt((n_eff - 2) / (1 - r ** 2))
    return float(2 * stats.t.sf(abs(t), df=n_eff - 2))


def partial_correlation(x: np.ndarray, y: np.ndarray,
                        covariates: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    cov = np.atleast_2d(np.asarray(covariates, dtype=float))
    if cov.shape[0] != len(x):
        cov = cov.T

    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(cov).all(axis=1)
    n = int(ok.sum())
    if n < cov.shape[1] + 5:
        return {"r_partial": np.nan, "n": n,
                "note": f"too few complete rows ({n})"}

    xo, yo, co = x[ok], y[ok], cov[ok]
    design = np.column_stack([np.ones(n), co])

    beta_x, *_ = np.linalg.lstsq(design, xo, rcond=None)
    beta_y, *_ = np.linalg.lstsq(design, yo, rcond=None)
    x_res = xo - design @ beta_x
    y_res = yo - design @ beta_y

    if np.std(x_res) == 0 or np.std(y_res) == 0:
        return {"r_partial": np.nan, "n": n, "note": "residual has zero variance"}

    r_partial = float(stats.pearsonr(x_res, y_res)[0])
    _, n_eff, _ = effective_sample_size(x_res, y_res)
    dof_eff = max(n_eff - cov.shape[1], 4)
    return {
        "r_partial": round(r_partial, 4),
        "n": n, "n_eff": round(n_eff, 1),
        "n_covariates": int(cov.shape[1]),
        "p_adjusted": adjusted_p_value(r_partial, dof_eff),
        "note": "linear control only",
    }


def build_regional_table(anomalies: xr.Dataset, fire_grid: pd.DataFrame,
                         era5_dir: str | Path | None = None,
                         var: str = "hcho_anomaly",
                         regions: dict | None = None) -> pd.DataFrame:
    regions = regions or REGIONS
    raw_var = "hcho_mean" if "hcho_mean" in anomalies else None

    fire = fire_grid.copy()
    fire["date"] = pd.to_datetime(fire["date"], errors="coerce")
    fire = fire.dropna(subset=["date"])

    met = _load_met(era5_dir) if era5_dir else None
    times = pd.DatetimeIndex(anomalies["time"].values)
    step = (times[1] - times[0]) if len(times) > 1 else pd.Timedelta(days=30)

    rows = []
    for name, (lon_min, lat_min, lon_max, lat_max) in regions.items():
        for t in times:
            rec: dict = {"region": name, "time": t}

            for key, source in (("hcho_anomaly", var), ("hcho_raw", raw_var)):
                if source is None:
                    continue
                rec[key] = _area_mean(anomalies[source].sel(time=t),
                                      lat_min, lat_max, lon_min, lon_max)

            window = fire[(fire["date"] >= t) & (fire["date"] < t + step)]
            box = window[
                window["latitude"].between(lat_min, lat_max)
                & window["longitude"].between(lon_min, lon_max)]
            rec["fire_count"] = float(box["fire_count"].sum()) if not box.empty else 0.0
            rec["fire_frp"] = float(box["frp_sum"].sum()) if not box.empty else 0.0

            if met is not None:
                for mv in ("t2m_daily", "blh_daily", "wind_speed_daily",
                           "precip_mm_daily"):
                    if mv in met:
                        try:
                            sel = met[mv].sel(time=slice(t, t + step)).mean("time")
                            rec[mv] = _area_mean(sel, lat_min, lat_max,
                                                 lon_min, lon_max)
                        except Exception:
                            rec[mv] = np.nan
            rows.append(rec)

    out = pd.DataFrame(rows)
    LOGGER.info("Regional table: %d regions x %d periods = %d rows, columns %s",
                out["region"].nunique(), out["time"].nunique(), len(out),
                [c for c in out.columns if c not in ("region", "time")])
    return out


def _area_mean(da: xr.DataArray, lat_min, lat_max, lon_min, lon_max) -> float:
    try:
        sub = da.sel(latitude=slice(lat_min, lat_max),
                     longitude=slice(lon_min, lon_max))
        if sub.sizes.get("latitude", 0) == 0:
            sub = da.sel(latitude=slice(lat_max, lat_min),
                         longitude=slice(lon_min, lon_max))
        return float(sub.mean(skipna=True))
    except Exception:
        return float("nan")


def _load_met(era5_dir: str | Path) -> xr.Dataset | None:
    from src.preprocessing.era5_process import add_derived, to_ist_days

    files = sorted(Path(era5_dir).glob("*.nc"))
    if not files:
        LOGGER.warning("No ERA5 files in %s; partial correlation will be "
                       "unavailable and only raw/anomaly correlations reported.",
                       era5_dir)
        return None
    from src.preprocessing.era5_process import open_many
    ds = open_many(files)
    return to_ist_days(add_derived(ds)).load()


def correlate_region(df: pd.DataFrame, region: str,
                     x_col: str = "fire_count",
                     y_cols=("hcho_raw", "hcho_anomaly"),
                     covariates=("t2m_daily", "blh_daily")) -> list[dict]:
    sub = df[df["region"] == region].sort_values("time")
    out: list[dict] = []

    fire_values = sub[x_col].replace([np.inf, -np.inf], np.nan).dropna()
    if fire_values.nunique() < 3:
        LOGGER.info("%s: fire_count takes only %d distinct value(s); no "
                    "correlation is possible. This is the expected result for "
                    "a reference region with no burning.",
                    region, fire_values.nunique())
        return [{"region": region, "y": "all", "kind": "skipped",
                 "n": len(sub), "note": f"only {fire_values.nunique()} "
                 f"distinct fire values - no variability to correlate"}]

    for y_col in y_cols:
        if y_col not in sub.columns:
            continue
        pair = sub[[x_col, y_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(pair) < 6 or pair[y_col].nunique() < 3:
            out.append({"region": region, "y": y_col, "kind": "pearson",
                        "n": len(pair), "note": "too few usable periods"})
            continue

        r_p, p_nominal = stats.pearsonr(pair[x_col], pair[y_col])
        r_s, p_spearman = stats.spearmanr(pair[x_col], pair[y_col])
        n, n_eff, ac = effective_sample_size(pair[x_col].values, pair[y_col].values)

        out.append({
            "region": region, "y": y_col, "kind": "pearson",
            "r": round(float(r_p), 4), "n": n, "n_eff": round(n_eff, 1),
            "autocorr_product": round(ac, 3),
            "p_nominal": float(p_nominal),
            "p_adjusted": adjusted_p_value(float(r_p), n_eff),
            "r_spearman": round(float(r_s), 4),
            "p_spearman": float(p_spearman),
            "defensible": False,
            "note": ("inflated by shared seasonality" if y_col == "hcho_raw"
                     else "recurring burning is absorbed into its own "
                          "climatology - do not read as 'no association'"),
        })

        available = [c for c in covariates if c in sub.columns
                     and sub[c].notna().sum() >= 6]
        if not available:
            continue
        full = sub[[x_col, y_col] + available].replace(
            [np.inf, -np.inf], np.nan).dropna()
        if len(full) < len(available) + 5:
            out.append({"region": region, "y": y_col, "kind": "partial",
                        "n": len(full),
                        "note": f"only {len(full)} complete rows; need "
                                f"{len(available) + 5}"})
            continue

        res = partial_correlation(full[x_col].values, full[y_col].values,
                                  full[available].values)
        is_raw = (y_col == "hcho_raw")
        out.append({
            "region": region, "y": y_col,
            "kind": "partial_raw" if is_raw else "partial_anomaly",
            "r": res.get("r_partial"), "n": res.get("n"),
            "n_eff": res.get("n_eff"), "p_adjusted": res.get("p_adjusted"),
            "controlled_for": ",".join(available),
            "defensible": bool(is_raw),
            "note": ("HEADLINE: removes the temperature-driven biogenic "
                     "confound while preserving the burning signal"
                     if is_raw else
                     "signal already removed by de-seasonalisation; "
                     "reported only for the confound cascade"),
        })
    return out


def lag_correlation(df: pd.DataFrame, region: str,
                    x_col: str = "fire_count", y_col: str = "hcho_anomaly",
                    max_lag: int = 5) -> pd.DataFrame:
    sub = df[df["region"] == region].sort_values("time").reset_index(drop=True)
    rows = []
    for lag in range(-max_lag, max_lag + 1):
        shifted = sub[y_col].shift(-lag) if lag >= 0 else sub[y_col].shift(-lag)
        pair = pd.DataFrame({"x": sub[x_col], "y": shifted}).replace(
            [np.inf, -np.inf], np.nan).dropna()
        if len(pair) < 6:
            rows.append({"region": region, "lag": lag, "n": len(pair),
                         "r": np.nan, "note": "too few overlapping periods"})
            continue
        r, p_nom = stats.pearsonr(pair["x"], pair["y"])
        _, n_eff, _ = effective_sample_size(pair["x"].values, pair["y"].values)
        rows.append({
            "region": region, "lag": lag, "n": len(pair),
            "n_eff": round(n_eff, 1), "r": round(float(r), 4),
            "p_nominal": float(p_nom),
            "p_adjusted": adjusted_p_value(float(r), n_eff),
            "interpretation": ("HCHO after fire (secondary/transport)" if lag > 0
                               else "simultaneous" if lag == 0
                               else "HCHO BEFORE fire - cannot be caused by it"),
        })
    out = pd.DataFrame(rows)
    if not out.empty and out["r"].notna().any():
        best = out.loc[out["r"].idxmax()]
        LOGGER.info("%s: strongest lag %+d periods (r=%.3f). %s",
                    region, int(best["lag"]), best["r"], best["interpretation"])
        if best["lag"] < 0:
            LOGGER.warning("%s: the peak is at a NEGATIVE lag. HCHO leading "
                           "fire cannot be caused by fire - a shared seasonal "
                           "driver likely survives in the anomaly.", region)
    return out


def run_all(anomalies_nc, fire_grid_csv, era5_dir, outdir,
            var: str = "hcho_anomaly", max_lag: int = 5) -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    anomalies = xr.open_dataset(anomalies_nc)
    if var not in anomalies:
        var = list(anomalies.data_vars)[0]
        LOGGER.warning("Using '%s' as the HCHO variable.", var)
    fire = pd.read_csv(fire_grid_csv)

    table = build_regional_table(anomalies, fire, era5_dir, var)
    table.to_csv(outdir / "fire_hcho_regional_table.csv", index=False)

    corr_rows, lag_frames = [], []
    for region in table["region"].unique():
        corr_rows.extend(correlate_region(table, region))
        lag_frames.append(lag_correlation(table, region, max_lag=max_lag))

    corr = pd.DataFrame(corr_rows)
    corr.to_csv(outdir / "fire_hcho_correlations.csv", index=False)
    lags = pd.concat(lag_frames, ignore_index=True) if lag_frames else pd.DataFrame()
    lags.to_csv(outdir / "fire_hcho_lag_correlations.csv", index=False)

    summary: dict = {}
    for region in table["region"].unique():
        def pick(y, kind):
            m = corr[(corr["region"] == region) & (corr["y"] == y)
                     & (corr["kind"] == kind)]
            if m.empty or "r" not in m.columns or pd.isna(m["r"].iloc[0]):
                return None
            return float(m["r"].iloc[0])
        summary[region] = {
            "r_raw": pick("hcho_raw", "pearson"),
            "r_anomaly": pick("hcho_anomaly", "pearson"),
            "r_partial_anomaly": pick("hcho_anomaly", "partial_anomaly"),
            "r_partial_raw_DEFENSIBLE": pick("hcho_raw", "partial_raw"),
        }

    pd.DataFrame(summary).T.to_csv(outdir / "fire_hcho_confound_summary.csv")
    LOGGER.info("=" * 74)
    LOGGER.info("CONFOUND CASCADE")
    LOGGER.info("  %-16s %9s %9s %11s %11s", "region", "r_raw", "r_anom",
                "r_part(an)", "r_part(RAW)")
    for region, v in summary.items():
        LOGGER.info("  %-16s %9s %9s %11s %11s", region,
                    _fmt(v["r_raw"]), _fmt(v["r_anomaly"]),
                    _fmt(v["r_partial_anomaly"]),
                    _fmt(v["r_partial_raw_DEFENSIBLE"]))
    LOGGER.info("-" * 74)
    LOGGER.info("r_raw   is inflated by the temperature-driven biogenic cycle.")
    LOGGER.info("r_anom  and r_part(an) DESTROY a recurring burning signal, "
                "because October's")
    LOGGER.info("        climatology already contains it. Do NOT read ~0 there "
                "as 'no association'.")
    LOGGER.info("r_part(RAW) is the HEADLINE: it removes the temperature "
                "confound specifically,")
    LOGGER.info("        while preserving the burning signal. Report this one.")
    return summary


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:+.3f}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Fire-HCHO association statistics.")
    p.add_argument("--anomalies", required=True)
    p.add_argument("--fire-grid", required=True)
    p.add_argument("--era5-dir", default="data/raw/meteorology/era5")
    p.add_argument("--outdir", default="outputs/hcho")
    p.add_argument("--var", default="hcho_anomaly")
    p.add_argument("--max-lag", type=int, default=5)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")
    run_all(args.anomalies, args.fire_grid, args.era5_dir, args.outdir,
            args.var, args.max_lag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
