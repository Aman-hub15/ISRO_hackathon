"""
make_figures.py - Phase 13: the publication figure set.

Produces the validation and model figures the brief's Fourteenth Task lists,
reading from the artefacts the earlier phases wrote. The map figures live in
mapping/make_maps.py and the EDA figures in eda/eda_figures.py; this module
covers the model-performance and results figures.

FIGURE CONVENTIONS APPLIED THROUGHOUT
-------------------------------------
  * axis units are always stated, because a concentration without a unit is
    not a result
  * a 1:1 line on every scatter, because a regression line alone hides bias
  * the regression slope printed on the figure, because a slope below 1 is
    the regression-to-the-mean that an AQI product must disclose
  * n on every panel
  * no figure implies more resolution than the data has

Usage
-----
    python -m src.report.make_figures --models-dir outputs/models \
        --target pm25 --outdir outputs/figures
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
from scipy import stats

LOGGER = logging.getLogger(__name__)

UNITS = {"pm25": r"$\mu$g m$^{-3}$", "pm10": r"$\mu$g m$^{-3}$",
         "no2": r"$\mu$g m$^{-3}$", "so2": r"$\mu$g m$^{-3}$",
         "o3": r"$\mu$g m$^{-3}$", "co": r"mg m$^{-3}$"}
LABELS = {"pm25": r"PM$_{2.5}$", "pm10": r"PM$_{10}$", "no2": r"NO$_2$",
          "so2": r"SO$_2$", "o3": r"O$_3$", "co": "CO"}


def _save(fig, outdir: Path, name: str) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Figure written: %s", path)
    return path


def fig_observed_vs_predicted(oof: pd.DataFrame, target: str, outdir: Path,
                              pred_col: str | None = None) -> Path | None:
    """
    Observed vs predicted, with the 1:1 line, the fit, and the slope printed.

    The 1:1 line is not decoration. A model can have r = 0.9 and still be
    systematically 40% low; only the 1:1 reference reveals that, and the
    slope quantifies it.
    """
    pred_col = pred_col or next(
        (c for c in oof.columns if c.startswith("pred_")
         and c not in ("pred_global_mean", "pred_climatology", "pred_persistence")),
        None)
    if pred_col is None or "y_true" not in oof.columns:
        return None

    sub = oof[["y_true", pred_col]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 20:
        return None
    x, y = sub["y_true"].values, sub[pred_col].values

    r = float(stats.pearsonr(x, y)[0])
    slope, intercept = np.polyfit(x, y, 1)
    rmse = float(np.sqrt(np.mean((y - x) ** 2)))
    bias = float(np.mean(y - x))
    r2 = 1 - np.sum((y - x) ** 2) / np.sum((x - x.mean()) ** 2)

    fig, ax = plt.subplots(figsize=(6.4, 6))
    ax.scatter(x, y, s=9, alpha=0.35, color="#4a6fa5", edgecolors="none")
    hi = float(max(x.max(), y.max())) * 1.05
    ax.plot([0, hi], [0, hi], "k--", linewidth=1.1, label="1:1")
    xs = np.linspace(0, hi, 50)
    ax.plot(xs, slope * xs + intercept, color="#c1442e", linewidth=1.4,
            label=f"fit: slope {slope:.2f}")

    unit = UNITS.get(target, "")
    label = LABELS.get(target, target)
    ax.set_xlabel(f"Observed {label} ({unit})")
    ax.set_ylabel(f"Predicted {label} ({unit})")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    ax.set_title(f"Out-of-fold prediction - {label}")
    ax.legend(loc="upper left", fontsize=8)

    stats_text = (f"n = {len(sub)}\nR$^2$ = {r2:.3f}\nr = {r:.3f}\n"
                  f"RMSE = {rmse:.1f}\nbias = {bias:+.1f}\nslope = {slope:.2f}")
    ax.text(0.97, 0.03, stats_text, transform=ax.transAxes, ha="right",
            va="bottom", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85))
    if slope < 0.85:
        ax.text(0.03, 0.97, "slope < 1: extremes under-predicted",
                transform=ax.transAxes, va="top", fontsize=7.5, color="#c1442e")

    return _save(fig, outdir, f"fig_obs_vs_pred_{target}.png")


def fig_residual_diagnostics(oof: pd.DataFrame, target: str, outdir: Path,
                             pred_col: str | None = None) -> Path | None:
    """
    Four residual panels: vs fitted, histogram, Q-Q, and vs observed level.

    The fourth panel is the one that matters for an AQI product: it shows
    heteroscedasticity, i.e. that the error grows with concentration, which
    is why a constant-width confidence band would be wrong.
    """
    pred_col = pred_col or next(
        (c for c in oof.columns if c.startswith("pred_")
         and c not in ("pred_global_mean", "pred_climatology", "pred_persistence")),
        None)
    if pred_col is None:
        return None
    sub = oof[["y_true", pred_col]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 30:
        return None

    obs, pred = sub["y_true"].values, sub[pred_col].values
    resid = pred - obs
    unit = UNITS.get(target, "")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))

    axes[0, 0].scatter(pred, resid, s=8, alpha=0.3, color="#4a6fa5",
                       edgecolors="none")
    axes[0, 0].axhline(0, color="black", linewidth=1)
    axes[0, 0].set_xlabel(f"Predicted ({unit})")
    axes[0, 0].set_ylabel(f"Residual ({unit})")
    axes[0, 0].set_title("Residual vs fitted")

    axes[0, 1].hist(resid, bins=45, color="#4a6fa5", edgecolor="white",
                    linewidth=0.4)
    axes[0, 1].axvline(0, color="black", linewidth=1)
    axes[0, 1].axvline(resid.mean(), color="#c1442e", linestyle="--",
                       label=f"mean {resid.mean():+.1f}")
    axes[0, 1].set_xlabel(f"Residual ({unit})")
    axes[0, 1].set_ylabel("count")
    axes[0, 1].set_title("Residual distribution")
    axes[0, 1].legend(fontsize=8)

    stats.probplot(resid, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("Normal Q-Q")
    axes[1, 0].get_lines()[0].set_markersize(3)
    axes[1, 0].get_lines()[0].set_alpha(0.4)

    bins = pd.qcut(obs, 8, duplicates="drop")
    groups, centres, spreads, means = [], [], [], []
    for name, idx in pd.Series(range(len(obs))).groupby(bins, observed=True):
        vals = resid[idx.values]
        groups.append(str(name))
        centres.append(obs[idx.values].mean())
        spreads.append(vals.std())
        means.append(vals.mean())
    axes[1, 1].errorbar(centres, means, yerr=spreads, fmt="o-",
                        color="#4a6fa5", ecolor="#9ab3d5", capsize=3)
    axes[1, 1].axhline(0, color="black", linewidth=1)
    axes[1, 1].set_xlabel(f"Observed {LABELS.get(target, target)} ({unit})")
    axes[1, 1].set_ylabel(f"Residual mean $\\pm$ sd ({unit})")
    axes[1, 1].set_title("Heteroscedasticity and level-dependent bias")

    fig.suptitle(f"Residual diagnostics - {LABELS.get(target, target)} "
                 f"(n = {len(sub)})", y=1.0)
    fig.tight_layout()
    return _save(fig, outdir, f"fig_residuals_{target}.png")


def fig_model_comparison(comparison_csv: str | Path, outdir: Path,
                         target: str) -> Path | None:
    """
    Model comparison with the climatology baseline marked.

    The baseline line is the point of the figure: a bar chart of R² without
    it invites the reader to admire 0.62 without knowing that location and
    season alone already give 0.18.
    """
    path = Path(comparison_csv)
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0).sort_values("r2")
    if df.empty:
        return None

    baselines = {"global_mean", "climatology", "persistence"}
    colours = ["#9aa5b1" if i in baselines else "#4a6fa5" for i in df.index]

    fig, ax = plt.subplots(figsize=(8, 0.45 * len(df) + 2))
    ax.barh(range(len(df)), df["r2"], color=colours)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df.index, fontsize=9)
    ax.set_xlabel("Out-of-fold R$^2$ (pooled)")
    ax.axvline(0, color="black", linewidth=0.9)

    if "climatology" in df.index:
        bar = float(df.loc["climatology", "r2"])
        ax.axvline(bar, color="#c1442e", linestyle="--", linewidth=1.3,
                   label=f"climatology baseline ({bar:.3f})")
        ax.legend(fontsize=8, loc="lower right")

    for i, (name, row) in enumerate(df.iterrows()):
        ax.text(row["r2"] + 0.01, i, f"{row['r2']:.3f}", va="center", fontsize=8)

    ax.set_title(f"Model comparison - {LABELS.get(target, target)}\n"
                 f"grey = baselines, blue = models")
    fig.tight_layout()
    return _save(fig, outdir, f"fig_model_comparison_{target}.png")


def fig_performance_by_stratum(by_station_csv, by_month_csv,
                               by_concentration_csv, outdir: Path,
                               target: str) -> Path | None:
    """
    Where, when and at what level the model fails.

    Three panels, because 'overall R² = 0.62' hides all three. The
    concentration panel in particular shows the slope collapsing in the top
    quartile, which is the limitation with consequences for a threshold-based
    product.
    """
    frames = {}
    for key, path in [("station", by_station_csv), ("month", by_month_csv),
                      ("concentration", by_concentration_csv)]:
        p = Path(path)
        if p.exists():
            df = pd.read_csv(p)
            if not df.empty:
                frames[key] = df
    if not frames:
        return None

    fig, axes = plt.subplots(1, len(frames), figsize=(5.2 * len(frames), 4.4))
    axes = np.atleast_1d(axes)

    for ax, (key, df) in zip(axes, frames.items()):
        label_col = df.columns[0]
        metric = "r2" if "r2" in df.columns else df.columns[-1]
        df = df.sort_values(metric)
        ax.barh(range(len(df)), df[metric], color="#4a6fa5")
        ax.set_yticks(range(len(df)))
        ax.set_yticklabels(df[label_col].astype(str), fontsize=7)
        ax.set_xlabel(metric.upper())
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"by {key}")
        if key == "concentration" and "slope" in df.columns:
            for i, s in enumerate(df["slope"]):
                ax.text(0.02, i, f"slope {s:.2f}", transform=ax.get_yaxis_transform(),
                        va="center", fontsize=6.5, color="#c1442e")

    fig.suptitle(f"Stratified performance - {LABELS.get(target, target)}", y=1.02)
    fig.tight_layout()
    return _save(fig, outdir, f"fig_stratified_{target}.png")


def fig_prediction_interval(intervals_csv, outdir: Path,
                            target: str) -> Path | None:
    """
    The prediction interval and its EMPIRICAL coverage.

    Nominal coverage is a claim; empirical coverage is a measurement. This
    figure reports the measurement, which is the honest number.
    """
    path = Path(intervals_csv)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    lo = next((c for c in df.columns if c.startswith("q0") and c != "q50"), None)
    hi = next((c for c in df.columns if c.startswith("q9")), None)
    if not (lo and hi and "y_true" in df.columns):
        return None

    sub = df[["y_true", lo, hi] + (["q50"] if "q50" in df.columns else [])].dropna()
    if len(sub) < 30:
        return None
    sub = sub.sort_values("y_true").reset_index(drop=True)
    inside = (sub["y_true"] >= sub[lo]) & (sub["y_true"] <= sub[hi])
    coverage = float(inside.mean())
    nominal = (int(hi[1:]) - int(lo[1:])) / 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    idx = np.arange(len(sub))
    axes[0].fill_between(idx, sub[lo], sub[hi], color="#9ab3d5", alpha=0.55,
                         label=f"{int(nominal * 100)}% interval")
    if "q50" in sub.columns:
        axes[0].plot(idx, sub["q50"], color="#c1442e", linewidth=1,
                     label="median prediction")
    axes[0].scatter(idx[~inside], sub.loc[~inside, "y_true"], s=7,
                    color="#7d2630", label="outside interval", zorder=3)
    axes[0].scatter(idx[inside], sub.loc[inside, "y_true"], s=4,
                    color="#2f3b45", alpha=0.35, label="inside", zorder=2)
    axes[0].set_xlabel("observations, sorted by observed value")
    axes[0].set_ylabel(f"{LABELS.get(target, target)} ({UNITS.get(target, '')})")
    axes[0].set_title(f"Prediction interval: {100 * coverage:.1f}% empirical "
                      f"vs {100 * nominal:.0f}% nominal")
    axes[0].legend(fontsize=7.5, loc="upper left")

    sub["_bin"] = pd.qcut(sub["y_true"], 5, duplicates="drop")
    rows = []
    for name, grp in sub.groupby("_bin", observed=True):
        ins = ((grp["y_true"] >= grp[lo]) & (grp["y_true"] <= grp[hi])).mean()
        rows.append({"bin": str(name), "coverage": ins, "n": len(grp)})

    cov = pd.DataFrame(rows)
    axes[1].bar(range(len(cov)), cov["coverage"], color="#4a6fa5")
    axes[1].axhline(nominal, color="#c1442e", linestyle="--",
                    label=f"nominal {nominal:.2f}")
    axes[1].set_xticks(range(len(cov)))
    axes[1].set_xticklabels(cov["bin"], rotation=25, ha="right", fontsize=7)
    axes[1].set_ylabel("empirical coverage")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Coverage by observed quintile")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    return _save(fig, outdir, f"fig_prediction_interval_{target}.png")


def fig_fire_hcho_lag(lag_csv, outdir: Path) -> Path | None:
    """
    Lag-correlation profile, with the negative lags marked as the control.

    A peak at a NEGATIVE lag means HCHO led the fire and cannot have been
    caused by it - so the shaded region is where a spurious result would
    show up, and the figure makes that visible rather than leaving it to a
    footnote.
    """
    path = Path(lag_csv)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty or "lag" not in df.columns:
        return None

    regions = df["region"].unique()
    fig, ax = plt.subplots(figsize=(8.4, 5))
    palette = ["#4a6fa5", "#c1442e", "#4a9d5f", "#e2a33c", "#8c2981",
               "#2f3b45", "#6f42a5"]
    for colour, region in zip(palette * 3, regions):
        sub = df[df["region"] == region].sort_values("lag")
        ax.plot(sub["lag"], sub["r"], "o-", label=region, color=colour,
                markersize=4, linewidth=1.2)

    ax.axhline(0, color="black", linewidth=0.9)
    ax.axvline(0, color="#777777", linestyle=":", linewidth=1)
    ax.axvspan(df["lag"].min() - 0.4, -0.4, color="#d1453c", alpha=0.08)
    ax.text(df["lag"].min() + 0.1, ax.get_ylim()[1] * 0.92,
            "HCHO leads fire:\ncannot be caused by it", fontsize=7.5,
            color="#7d2630", va="top")

    ax.set_xlabel("lag (periods; positive = HCHO after fire)")
    ax.set_ylabel("Pearson r (fire count vs HCHO anomaly)")
    ax.set_title("Fire-HCHO lag correlation, by region")
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    return _save(fig, outdir, "fig_fire_hcho_lag.png")


def fig_confound_cascade(confound_csv, outdir: Path) -> Path | None:
    """
    raw -> anomaly -> partial, per region: the confound cascade.

    The single most important figure of Objective 2. It shows how much of
    the apparent fire-HCHO relationship was seasonality and how much was
    meteorology, leaving only r_partial as a defensible association.
    """
    path = Path(confound_csv)
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0)
    if df.empty:
        return None

    stages = [c for c in ("r_raw", "r_anomaly", "r_partial") if c in df.columns]
    if len(stages) < 2:
        return None

    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.8 / len(stages)
    colours = {"r_raw": "#9aa5b1", "r_anomaly": "#4a6fa5", "r_partial": "#c1442e"}
    labels = {"r_raw": "raw (inflated by seasonality)",
              "r_anomaly": "anomaly (seasonality removed)",
              "r_partial": "partial (meteorology also removed)"}

    x = np.arange(len(df))
    for i, stage in enumerate(stages):
        ax.bar(x + i * width, df[stage].astype(float), width,
               label=labels[stage], color=colours[stage])

    ax.set_xticks(x + width * (len(stages) - 1) / 2)
    ax.set_xticklabels(df.index, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("correlation with fire count")
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_title("The confound cascade: only the partial correlation is "
                 "defensible as an association with burning")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, outdir, "fig_confound_cascade.png")


def make_all(models_dir: str | Path, target: str, outdir: str | Path,
             hcho_dir: str | Path = "outputs/hcho",
             report_dir: str | Path = "outputs/report") -> list[Path]:
    """Produce every Phase 13 figure the available artefacts permit."""
    models_dir, outdir = Path(models_dir), Path(outdir)
    hcho_dir, report_dir = Path(hcho_dir), Path(report_dir)
    tdir = models_dir / target
    made: list[Path] = []

    oof_path = tdir / "oof_predictions_grouped.csv"
    if oof_path.exists():
        oof = pd.read_csv(oof_path)
        for fn in (fig_observed_vs_predicted, fig_residual_diagnostics):
            try:
                p = fn(oof, target, outdir)
                if p:
                    made.append(p)
            except Exception as exc:                    # noqa: BLE001
                LOGGER.error("%s failed: %s", fn.__name__, exc)
    else:
        LOGGER.warning("No OOF predictions at %s; model figures skipped.", oof_path)

    for fn, args in [
        (fig_model_comparison, (tdir / "comparison_grouped.csv", outdir, target)),
        (fig_performance_by_stratum, (tdir / "by_station_grouped.csv",
                                      tdir / "by_month_grouped.csv",
                                      tdir / "by_concentration_grouped.csv",
                                      outdir, target)),
        (fig_prediction_interval, (report_dir / f"prediction_intervals_{target}.csv",
                                   outdir, target)),
        (fig_fire_hcho_lag, (hcho_dir / "fire_hcho_lag_correlations.csv", outdir)),
        (fig_confound_cascade, (hcho_dir / "fire_hcho_confound_summary.csv", outdir)),
    ]:
        try:
            p = fn(*args)
            if p:
                made.append(p)
        except Exception as exc:                        # noqa: BLE001
            LOGGER.error("%s failed: %s", fn.__name__, exc)

    LOGGER.info("Produced %d report figures in %s", len(made), outdir)
    return made


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Phase 13 publication figures.")
    p.add_argument("--models-dir", default="outputs/models")
    p.add_argument("--target", default="pm25")
    p.add_argument("--outdir", default="outputs/figures")
    p.add_argument("--hcho-dir", default="outputs/hcho")
    p.add_argument("--report-dir", default="outputs/report")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")
    make_all(args.models_dir, args.target, args.outdir, args.hcho_dir,
             args.report_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
