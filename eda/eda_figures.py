"""
eda_figures.py - The seven EDA figures, written straight to PNG.

PHASE 5. These feed into the final report's figure list.

Figure 2 (availability heatmap) is the most underrated: it instantly reveals
a station that went offline for three weeks, a satellite gap during a cloudy
spell, and whether the training data is evenly distributed in time.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                   # no display needed; safe on a server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

POLLUTANTS = ["pm25", "pm10", "no2", "so2", "co", "o3"]


def _save(fig, outdir: Path, name: str) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Figure written: %s", path)
    return path


def fig1_distributions(df: pd.DataFrame, outdir: Path) -> Path | None:
    """Histograms of all pollutants, log-x where skewed."""
    cols = [c for c in POLLUTANTS if c in df.columns and df[c].notna().sum() > 20]
    if not cols:
        return None
    ncols = min(3, len(cols))
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.2 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, cols):
        s = df[col].dropna()
        ax.hist(s, bins=40, color="#4a6fa5", edgecolor="white", linewidth=0.4)
        ax.axvline(s.median(), color="#c1442e", linestyle="--", linewidth=1.2,
                   label=f"median {s.median():.1f}")
        ax.set_title(col)
        ax.set_ylabel("count")
        ax.legend(fontsize=8)
    for ax in axes[len(cols):]:
        ax.set_visible(False)
    fig.suptitle("Figure 1 - Pollutant distributions", y=1.01)
    return _save(fig, outdir, "fig01_distributions.png")


def fig2_availability_heatmap(df: pd.DataFrame, outdir: Path,
                              column: str = "pm25") -> Path | None:
    """
    Data availability: station (y) by date (x).

    Reveals offline stations, satellite gaps and uneven temporal coverage
    in one glance.
    """
    if column not in df.columns:
        return None
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    pivot = (work.pivot_table(index="station_id", columns="date",
                              values=column, aggfunc="first")
                 .notna().astype(int))
    if pivot.empty:
        return None

    fig, ax = plt.subplots(figsize=(max(8, 0.06 * pivot.shape[1]),
                                    max(3, 0.28 * pivot.shape[0])))
    ax.imshow(pivot.values, aspect="auto", cmap="Blues",
              interpolation="nearest", vmin=0, vmax=1)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=7)
    step = max(1, pivot.shape[1] // 12)
    ax.set_xticks(range(0, pivot.shape[1], step))
    ax.set_xticklabels([d.strftime("%d %b") for d in pivot.columns[::step]],
                       rotation=45, ha="right", fontsize=7)
    ax.set_title(f"Figure 2 - {column} availability (dark = present)")
    return _save(fig, outdir, "fig02_availability_heatmap.png")


def fig3_core_relationship(df: pd.DataFrame, outdir: Path) -> Path | None:
    """
    aod_over_blh vs pm25, coloured by month - the core physical relationship.

    This single scatter is the fastest test of whether Phases 1-4 worked.
    Expect a positive relationship with r roughly 0.45-0.70. Near zero means
    something upstream is broken; above 0.85 means check for leakage.
    """
    if not {"aod_over_blh", "pm25"} <= set(df.columns):
        return None
    sub = df[["aod_over_blh", "pm25", "date"]].replace(
        [np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 30:
        return None
    months = pd.to_datetime(sub["date"]).dt.month

    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(sub["aod_over_blh"], sub["pm25"], c=months, s=14,
                    alpha=0.6, cmap="twilight_shifted")
    fig.colorbar(sc, ax=ax, label="month")
    r = sub[["aod_over_blh", "pm25"]].corr().iloc[0, 1]
    ax.set_xlabel("AOD / boundary layer height  (m$^{-1}$)")
    ax.set_ylabel(r"PM$_{2.5}$  ($\mu$g m$^{-3}$)")
    ax.set_title(f"Figure 3 - Core relationship: r = {r:.3f}, n = {len(sub)}")
    return _save(fig, outdir, "fig03_core_relationship.png")


def fig4_stratified_blh(strat: pd.DataFrame, outdir: Path) -> Path | None:
    """
    Correlation vs BLH quartile - the boundary-layer mechanism.

    A monotonically decreasing bar chart is the result you want: it shows the
    column becomes a worse surface proxy as mixing deepens, exactly as
    theory predicts.
    """
    if strat is None or strat.empty or "pearson_r" not in strat.columns:
        return None
    label_col = next((c for c in strat.columns if c.endswith("_range")), None)
    if label_col is None:
        return None

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(strat)), strat["pearson_r"], color="#4a6fa5")
    ax.set_xticks(range(len(strat)))
    ax.set_xticklabels(strat[label_col], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Pearson r (AOD vs PM$_{2.5}$)")
    ax.set_xlabel("Boundary layer height stratum")
    ax.set_title("Figure 4 - AOD-PM$_{2.5}$ correlation weakens as mixing deepens")
    ax.axhline(0, color="black", linewidth=0.8)
    return _save(fig, outdir, "fig04_stratified_blh.png")


def fig5_seasonal_series(df: pd.DataFrame, outdir: Path) -> Path | None:
    """
    Monthly PM2.5, HCHO column and fire count on shared time axis.

    The OFFSET between the fire peak and the PM2.5 peak is itself a finding:
    it shows winter PM2.5 in the IGP is driven more by meteorological
    trapping than by burning, which is a much-argued point your data can
    speak to.
    """
    need = [c for c in ("pm25", "hcho_col", "fire_count_100km") if c in df.columns]
    if "pm25" not in need:
        return None
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    daily = work.groupby("date").agg(
        {c: ("sum" if c.startswith("fire_") else "mean") for c in need})

    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    ax1.plot(daily.index, daily["pm25"], color="#c1442e", linewidth=1.6,
             label=r"PM$_{2.5}$")
    ax1.set_ylabel(r"PM$_{2.5}$  ($\mu$g m$^{-3}$)", color="#c1442e")
    ax1.tick_params(axis="y", labelcolor="#c1442e")

    if "fire_count_100km" in daily.columns:
        ax2 = ax1.twinx()
        ax2.fill_between(daily.index, daily["fire_count_100km"], color="#e2a33c",
                         alpha=0.35, label="fire count (100 km)")
        ax2.set_ylabel("fire detections within 100 km (all stations)",
                       color="#a9761f")
        ax2.tick_params(axis="y", labelcolor="#a9761f")

    ax1.set_xlabel("date (IST)")
    ax1.set_title("Figure 5 - Seasonal evolution: burning versus accumulation")
    fig.autofmt_xdate()
    return _save(fig, outdir, "fig05_seasonal_series.png")


def fig6_correlation_heatmap(corr: pd.DataFrame, outdir: Path,
                             max_features: int = 28) -> Path | None:
    """Correlation heatmap of the feature set - the collinearity structure."""
    if corr is None or corr.empty:
        return None
    sub = corr.iloc[:max_features, :max_features]
    fig, ax = plt.subplots(figsize=(0.4 * len(sub) + 3, 0.4 * len(sub) + 2))
    im = ax.imshow(sub.values, cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, label="Spearman r", shrink=0.8)
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels(sub.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels(sub.index, fontsize=6)
    ax.set_title("Figure 6 - Feature correlation structure")
    return _save(fig, outdir, "fig06_correlation_heatmap.png")


def fig7_station_boxplot(df: pd.DataFrame, outdir: Path,
                         column: str = "pm25") -> Path | None:
    """
    PM2.5 by station, ordered by median.

    This is the between-station variance that grouped cross-validation must
    survive. Wide spread here is why a random split would inflate your score.
    """
    if column not in df.columns:
        return None
    groups = [(sid, g[column].dropna().values)
              for sid, g in df.groupby("station_id") if g[column].notna().sum() >= 5]
    if not groups:
        return None
    groups.sort(key=lambda t: np.median(t[1]))

    fig, ax = plt.subplots(figsize=(max(7, 0.42 * len(groups)), 4.5))
    # matplotlib >= 3.9 renamed boxplot's 'labels' to 'tick_labels'. Support both
    # so the figure renders on either version rather than failing silently.
    kw = dict(showfliers=False, patch_artist=True,
              boxprops=dict(facecolor="#9ab3d5", edgecolor="#39506f"),
              medianprops=dict(color="#c1442e", linewidth=1.4))
    names = [s for s, _ in groups]
    try:
        ax.boxplot([v for _, v in groups], tick_labels=names, **kw)
    except TypeError:
        ax.boxplot([v for _, v in groups], labels=names, **kw)
    ax.set_ylabel(f"{column}")
    ax.set_xlabel("station")
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
    ax.set_title(f"Figure 7 - {column} by station (ordered by median)")
    return _save(fig, outdir, "fig07_station_boxplot.png")


def make_all(df: pd.DataFrame, outdir: str | Path,
             strat: pd.DataFrame | None = None,
             corr: pd.DataFrame | None = None) -> list[Path]:
    """Produce every figure that the available columns permit."""
    outdir = Path(outdir)
    made = []
    for fn, args in [
        (fig1_distributions, (df, outdir)),
        (fig2_availability_heatmap, (df, outdir)),
        (fig3_core_relationship, (df, outdir)),
        (fig4_stratified_blh, (strat, outdir)),
        (fig5_seasonal_series, (df, outdir)),
        (fig6_correlation_heatmap, (corr, outdir)),
        (fig7_station_boxplot, (df, outdir)),
    ]:
        try:
            p = fn(*args)
            if p:
                made.append(p)
        except Exception as exc:                    # noqa: BLE001
            LOGGER.error("Figure %s failed: %s", fn.__name__, exc)
    LOGGER.info("Produced %d figures in %s", len(made), outdir)
    return made
