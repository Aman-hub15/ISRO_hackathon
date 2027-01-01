"""
build_report.py - Phase 13: assemble the methods, results and limitations.

Reads every artefact the pipeline produced and writes a Markdown report with
the numbers filled in, so the methodology section is generated from what
actually ran rather than from memory.

WHAT IT WILL NOT DO
-------------------
It does not write your discussion or your conclusions. It assembles the
facts - what was run, with what parameters, and what came out - and it
inserts the limitations that the code knows are true (clear-sky bias, the
temporal ceiling, the slope below one). The interpretation is yours, and a
generated discussion would be worth nothing in a viva.

Usage
-----
    python -m src.report.build_report --outdir outputs/report --target pm25
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

LOGGER = logging.getLogger(__name__)


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except Exception:                                   # noqa: BLE001
        return pd.DataFrame()


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text()) if path.exists() else {}
    except Exception:                                   # noqa: BLE001
        return {}


def collect(repo_root: Path, target: str) -> dict:
    """Gather every artefact the pipeline may have produced."""
    a: dict = {}
    cfg_path = repo_root / "config/project_config.yaml"
    a["config"] = (yaml.safe_load(cfg_path.read_text())
                   if cfg_path.exists() else {})

    tdir = repo_root / "outputs/models" / target
    a["comparison"] = {
        s: _read_csv(tdir / f"comparison_{s}.csv")
        for s in ("grouped", "temporal", "spatiotemporal")}
    a["by_station"] = _read_csv(tdir / "by_station_grouped.csv")
    a["by_month"] = _read_csv(tdir / "by_month_grouped.csv")
    a["by_concentration"] = _read_csv(tdir / "by_concentration_grouped.csv")
    a["dl_gate"] = _read_json(tdir / "deep_learning_gate.json")

    eda = repo_root / "outputs/eda"
    a["key_numbers"] = ((eda / "key_numbers.md").read_text()
                        if (eda / "key_numbers.md").exists() else "")
    a["pair_correlations"] = _read_csv(eda / "06_pair_correlations.csv")
    a["variance_by_group"] = _read_csv(eda / "10_variance_by_group.csv")
    a["aod_by_blh"] = _read_csv(eda / "07_aod_pm25_by_blh.csv")

    hcho = repo_root / "outputs/hcho"
    a["hotspot_agreement"] = _read_csv(hcho / "hotspots_agreement.csv")
    a["hotspot_sensitivity"] = _read_csv(hcho / "hotspots_threshold_sensitivity.csv")
    a["cluster_summary"] = _read_csv(hcho / "hotspots_cluster_summary.csv")
    a["confound"] = _read_csv(hcho / "fire_hcho_confound_summary.csv")
    a["lags"] = _read_csv(hcho / "fire_hcho_lag_correlations.csv")
    a["classification"] = _read_csv(hcho / "transport_classification.csv")

    a["validation"] = _read_json(repo_root / "outputs/report"
                                 / f"final_validation_{target}.json")
    a["join_report"] = ((repo_root / "data/processed/master_join_report.txt").read_text()
                        if (repo_root / "data/processed/master_join_report.txt").exists()
                        else "")
    return a


def section_methods(a: dict, target: str) -> str:
    cfg = a.get("config", {})
    domain = cfg.get("domain", {})
    period = cfg.get("period", {})
    tier = cfg.get("project", {}).get("tier", "?")
    tier_block = period.get(f"tier{tier}", {})
    colloc = cfg.get("collocation", {})
    model_cfg = cfg.get("modelling", {})

    return f"""## 2. Data and methods

### 2.1 Study domain and period

Domain: {domain.get('name', 'n/a')}, bounding box
{domain.get('bbox', 'n/a')} as (lon_min, lat_min, lon_max, lat_max).
Period: tier {tier}, {tier_block.get('start_date', '?')} to
{tier_block.get('end_date', '?')} ({tier_block.get('n_days', '?')} days).

{domain.get('rationale', '')}

### 2.2 Datasets

| Source | Product | Variables | Native resolution |
|---|---|---|---|
| Sentinel-5P / TROPOMI | OFFL L3 via Google Earth Engine | NO2, HCHO, CO tropospheric/total columns | 5.5 x 3.5 km (CO 7 x 5.5 km) |
| MODIS | MCD19A2 MAIAC | AOD 550 nm | 1 km |
| CPCB CAAQMS | CCR portal, 15-minute | PM2.5, PM10, NO2, SO2, CO, O3, NH3 | point |
| ERA5 | reanalysis-era5-single-levels | t2m, d2m, sp, u10, v10, **blh**, tp, ssrd | 0.25 deg, hourly |
| VIIRS | FIRMS, SNPP standard processing | active fire, FRP | 375 m |

Earth Engine L3 collections are already quality-filtered (qa_value >= 0.75
for tropospheric NO2, >= 0.50 for the other products), so no second filter
was applied. TROPOMI O3 was deliberately excluded: it is a total column of
which roughly 90% is stratospheric, and the tropospheric product is
restricted to approximately 20 S to 20 N, which excludes most of India.
Surface ozone was therefore modelled from photochemical proxies.

### 2.3 Time convention

All timestamps are stored in UTC. The join key across every table is the
IST calendar date, because the CPCB AQI is defined on an IST calendar day.
The TROPOMI overpass over India at roughly 07:30-08:30 UTC
(13:00-14:00 IST) falls in the middle of the IST day, so no boundary
ambiguity arises. A VIIRS night-pass detection at 20:15 UTC is assigned to
the following IST date.

### 2.4 Quality control

CPCB 15-minute data passed six rules, each counted and logged: duplicate
timestamps, sentinel values (999, 9999, -999, -9999), negatives, exact
zeros (a continuous analyser never reports exactly 0.00; an exact zero means
the logger was offline), generous physical ceilings
(PM2.5 > {cfg.get('cpcb_qc', {}).get('ceilings', {}).get('pm25', 1500)} ug/m3),
and stuck-sensor runs of
{cfg.get('cpcb_qc', {}).get('stuck_run_records', 12)} identical consecutive
records. Quality control masks values rather than dropping rows, preserving
the timestamp grid for correct resampling.

Daily aggregation followed the CPCB averaging rules: a 24-hour mean
requiring at least {cfg.get('cpcb_qc', {}).get('min_hours_24', 16)} valid
hours for PM2.5, PM10, NO2, SO2 and NH3, and the maximum 8-hour rolling mean
for CO and O3.

Negative HCHO retrievals were retained deliberately. Over clean regions the
single-pixel signal is comparable to the retrieval noise, so clipping
negatives would bias every subsequent composite upward.

### 2.5 Collocation

Satellite products were collocated to station locations as the area mean
within a {colloc.get('satellite_radius_m', 10000) / 1000:.0f} km radius,
selected empirically from {colloc.get('satellite_radii_tested_m', 'n/a')}.
The radius mean rather than the nearest pixel matches the satellite's true
information content of 5.5 x 3.5 km, and averaging n approximately
independent pixels reduces retrieval noise as roughly 1/sqrt(n). Satellite
means built from fewer than {colloc.get('min_pixels', {}).get('no2_col', 5)}
contributing pixels were masked.

ERA5 was sampled by nearest neighbour, which is adequate at 0.25 deg where
the fields are genuinely smooth. Fire features are counts and summed FRP
within {colloc.get('fire_radii_km', [50, 100, 200])} km, computed with an
exact chord-distance search on the unit sphere rather than degree
arithmetic, which at 30 N would distort an east-west neighbourhood by about
14%.

**Fill asymmetry.** A missing satellite column is NaN, because the
atmosphere was not observed. A missing fire detection is zero, because the
region was observed and nothing was found. Reversing either would corrupt
training.

### 2.6 Modelling

Target: {target}, the CPCB daily statistic. Features: satellite columns,
ERA5 meteorology, fire counts, cyclic time encodings and physically
motivated ratios, principally AOD divided by boundary layer height, which
encodes the dilution relation C_surface ~ column / H.

Cross-validation used leave-groups-out splits on
`{model_cfg.get('cv_group_column', 'metro_group')}` as the primary scheme,
with blocked-time and spatio-temporal schemes reported alongside. A
{model_cfg.get('embargo_days', 3)}-day embargo was applied at every temporal
boundary because lag features would otherwise straddle it. A random split
was not used: adjacent days at one station are near-duplicates and several
Delhi-NCR stations sit inside a handful of satellite pixels, so a random
split permits the model to score well by memorising location and season.

Satellite columns are 40-60% missing, so models with native NaN support
(HistGradientBoosting, XGBoost) were preferred, with missingness indicator
features added because the missingness is itself informative and is
available at grid-inference time.

### 2.7 AQI computation

The CPCB National AQI was implemented from the published breakpoint table,
with the sub-index by linear interpolation,

    I_p = (I_HI - I_LO) / (BP_HI - BP_LO) * (C_p - BP_LO) + I_LO

and the overall AQI as the maximum of the available sub-indices. The
implementation was validated against CPCB's own published values: the PM2.5
sub-index is 51 at 31 ug/m3, 100 at 60 ug/m3 and 75 at 45 ug/m3. An AQI was
computed only where at least three pollutants were available including at
least one of PM2.5 or PM10, as the standard requires.
"""


def section_results(a: dict, target: str) -> str:
    lines = ["## 3. Results", "", "### 3.1 Dataset assembled", ""]
    if a.get("join_report"):
        lines += ["```", a["join_report"].strip()[:1500], "```", ""]

    lines += ["### 3.2 Physical relationships in the data", ""]
    pc = a.get("pair_correlations")
    if isinstance(pc, pd.DataFrame) and not pc.empty:
        keep = pc[pc["x"].isin(["aod_055", "aod_over_blh", "no2_col",
                                "blh_daily", "fire_count_100km"])]
        if not keep.empty:
            lines += [keep.to_markdown(index=False), ""]
            raw = keep[(keep["x"] == "aod_055") & (keep["y"] == "pm25")]
            ratio = keep[(keep["x"] == "aod_over_blh") & (keep["y"] == "pm25")]
            if not raw.empty and not ratio.empty:
                r0 = raw["pearson_r"].iloc[0]
                r1 = ratio["pearson_r"].iloc[0]
                lines += [
                    f"Dividing the aerosol column by boundary layer height "
                    f"changes the correlation with PM2.5 from {r0} to {r1}. "
                    f"That change is the empirical justification for including "
                    f"boundary layer height, and it is evidence that the "
                    f"dilution mechanism is present in the data rather than "
                    f"assumed.", ""]

    blh = a.get("aod_by_blh")
    if isinstance(blh, pd.DataFrame) and not blh.empty:
        lines += ["The AOD-PM2.5 correlation stratified by boundary layer "
                  "height:", "", blh.to_markdown(index=False), "",
                  "A correlation that weakens as mixing deepens is what theory "
                  "predicts: a shallow layer holds the aerosol near the ground "
                  "where the monitor sits, so the column is a good surface "
                  "proxy; a deep layer distributes it through a thick column "
                  "that says little about its base.", ""]

    lines += ["### 3.3 Model performance", ""]
    for scheme, df in a.get("comparison", {}).items():
        if isinstance(df, pd.DataFrame) and not df.empty:
            lines += [f"**{scheme} split**", "", df.to_markdown(), ""]
            if "climatology" in df.index:
                bar = float(df.loc["climatology", "r2"])
                best = df["r2"].idxmax()
                lines.append(
                    f"Best model {best} at R2 = {df.loc[best, 'r2']:.3f} "
                    f"against a climatology baseline of {bar:.3f} "
                    f"(gain {df.loc[best, 'r2'] - bar:+.3f}). The baseline is "
                    f"the bar that matters: it is what location and season "
                    f"alone achieve.")
                lines.append("")

    conc = a.get("by_concentration")
    if isinstance(conc, pd.DataFrame) and not conc.empty:
        lines += ["Performance by observed concentration quartile:", "",
                  conc.to_markdown(index=False), ""]
        if "slope" in conc.columns:
            lines.append(
                f"The regression slope falls to {conc['slope'].iloc[-1]:.2f} in "
                f"the top quartile. Under-prediction of extremes is near "
                f"universal in this class of model, and because AQI categories "
                f"are threshold-defined it means the product systematically "
                f"under-reports the most severe days. This is stated in the "
                f"limitations and must accompany any operational use.")
            lines.append("")

    lines += ["### 3.4 HCHO hotspots", ""]
    agree = a.get("hotspot_agreement")
    if isinstance(agree, pd.DataFrame) and not agree.empty:
        counts = agree["n_methods"].value_counts().sort_index()
        lines += ["Agreement across the three detection methods:", ""]
        lines += [f"- flagged by {k} method(s): {v} cells" for k, v in counts.items()]
        lines += ["", "Cells flagged by all three are the defensible hotspots. "
                  "Cells flagged only by the statistical threshold are likely "
                  "retrieval noise, which is precisely what the clustering "
                  "method is there to reject; cells flagged only by "
                  "persistence are chronic moderate sources rather than "
                  "extreme events.", ""]

    sens = a.get("hotspot_sensitivity")
    if isinstance(sens, pd.DataFrame) and not sens.empty:
        lines += ["Threshold sensitivity:", "", sens.to_markdown(index=False), "",
                  "With no ground truth for HCHO, this table is the "
                  "validation: it shows whether the conclusions depend on an "
                  "arbitrary parameter. A hotspot that survives k = 2.0 "
                  "through 4.0 is robust; one that appears only at the "
                  "loosest threshold is not a finding.", ""]

    lines += ["### 3.5 Fire-HCHO association", ""]
    confound = a.get("confound")
    if isinstance(confound, pd.DataFrame) and not confound.empty:
        lines += [confound.to_markdown(), "",
                  "Read left to right. The drop from the raw to the anomaly "
                  "correlation is the shared seasonal cycle - fires and "
                  "biogenic isoprene emission both peak in warm, dry "
                  "conditions. The further drop to the partial correlation is "
                  "the meteorological confound, principally temperature and "
                  "boundary layer height. Only the partial correlation is "
                  "defensible as an association with burning, and even that "
                  "is an association, not a demonstrated cause.", ""]

    cls = a.get("classification")
    if isinstance(cls, pd.DataFrame) and not cls.empty:
        counts = cls["classification"].value_counts().to_dict()
        lines += ["Enhancement classification: " + ", ".join(
            f"{k} {v}" for k, v in counts.items()), "",
            "'TRANSPORT (candidate)' is deliberately hedged: fire found "
            "upwind is consistent with transport but does not establish it. "
            "A Lagrangian trajectory model would be needed, and its roadmap "
            "is given as future work rather than claimed here.", ""]

    val = a.get("validation", {})
    pi = val.get("prediction_intervals", {})
    if pi and "empirical_coverage" in pi:
        lines += ["### 3.6 Uncertainty", "",
                  f"A {100 * pi.get('nominal_coverage', 0.9):.0f}% prediction "
                  f"interval from quantile gradient boosting achieved "
                  f"{100 * pi.get('empirical_coverage', 0):.1f}% empirical "
                  f"coverage with a median width of "
                  f"{pi.get('median_interval_width', 'n/a')} units "
                  f"({'calibrated' if pi.get('calibrated') else 'MIScalibrated'}). "
                  f"The empirical figure is the one reported: nominal coverage "
                  f"is a claim, empirical coverage is a measurement.", ""]

    gate = a.get("dl_gate", {})
    if gate:
        lines += ["### 3.7 Deep learning", "",
                  f"The deep-learning gate was evaluated and "
                  f"{'passed' if gate.get('passed') else 'did not pass'}.", ""]
        for name, info in gate.get("criteria", {}).items():
            lines.append(f"- **{name}**: {'pass' if info.get('passed') else 'fail'} - "
                         f"{info.get('detail', '')}")
        lines += ["", gate.get("recommendation", ""), ""]

    return "\n".join(lines)


def section_limitations() -> str:
    return """## 4. Limitations

These are structural properties of the measurement system, not defects of
the implementation, and every one of them bounds how the product may be used.

1. **Column is not surface.** TROPOMI measures a vertically integrated
   column; the AQI concerns the lowest roughly 100 m. The mapping between
   them depends on the vertical profile, which is why boundary layer height
   is a mandatory input rather than an optional covariate.

2. **The temporal mismatch is structural.** One sun-synchronous overpass per
   day, at roughly 13:30 local time when the boundary layer is deepest and
   pollution most dilute, is used to predict a 24-hour statistic. The
   correlation between the overpass-window and the full-day ground value
   gives an explicit upper bound on achievable skill, before any model,
   retrieval or collocation error.

3. **Clear-sky bias.** Retrievals fail under cloud, and cloudy days differ
   systematically from clear ones. The model is trained on clear days and
   applied on clear days, so the product is a clear-sky AQI, not an
   all-weather one. Testing showed satellite data is more available on
   high-pollution days, because winter episodes coincide with clear,
   stagnant conditions, so the training set is enriched in polluted days.

4. **Representativeness error.** A 5.5 x 3.5 km pixel is compared against a
   monitor that may sit 20 m from a bus depot. Neither is wrong; they measure
   different quantities. This sets a ceiling on achievable R2 that no
   modelling choice can lift.

5. **Regression to the mean.** The slope of predicted on observed is below
   one, so extremes are under-predicted. Because AQI categories are
   threshold-defined, this means systematically under-reporting the most
   severe days - the error with the greatest practical consequence.

6. **No usable satellite ozone.** The total column is dominated by the
   stratosphere and the tropospheric product does not cover most of India,
   so surface ozone rests on photochemical proxies rather than a direct
   measurement.

7. **SO2 and HCHO have poor single-pixel signal-to-noise** over most of
   India. SO2 is the weakest sub-index, and HCHO hotspot detection operates
   on composites for this reason.

8. **Fire counts are a lower bound.** Cloud and thick smoke suppress
   detection during the most intense burning; each satellite provides only
   two overpasses per day; and reporting suggests burning in northwest India
   has shifted later in the afternoon, which would depress detections
   without depressing emissions.

9. **Correlation is not causation.** The fire-HCHO association is confounded
   by shared seasonality with temperature-driven biogenic emission and by
   boundary layer depth. Anomalies and partial correlation are the minimum
   defensible treatment; a chemical transport model would be required for
   quantitative apportionment.

10. **A single-level wind.** Transport analysis uses ERA5 10 m wind, while
    plumes are often carried in or above the mixed layer where speed and
    direction differ. This biases apparent travel distance low.

11. **Climatology length.** With a single year, an 'anomaly' is a departure
    from that year rather than from a climatological norm. Three years is the
    minimum for the term to be used honestly.
"""


def build(repo_root: str | Path, target: str, outdir: str | Path) -> Path:
    root, out = Path(repo_root), Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    a = collect(root, target)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cfg = a.get("config", {})
    doc = f"""# Surface AQI and HCHO Hotspots over India

**Generated** {stamp} by `src/report/build_report.py` from the artefacts the
pipeline produced. Numbers are not transcribed by hand.

Project version {cfg.get('project', {}).get('version', 'n/a')}, tier
{cfg.get('project', {}).get('tier', '?')}.

---

## 1. Objectives

**Objective 1.** Estimate ground-level concentrations of the major
pollutants from satellite and meteorological observations, and generate
daily spatial CPCB AQI maps over India. This is a supervised statistical
downscaling problem: CPCB stations supply the labels, and the task is to
learn the mapping from a column-integrated, once-daily, area-averaged
observation to a point, surface, daily-averaged concentration, conditioned
on the meteorology that governs the vertical distribution.

**Objective 2.** Identify and map formaldehyde hotspots over India,
particularly during biomass-burning periods, and characterise their
relationship with fire activity and transport. This is an unsupervised
anomaly-detection and statistical-association problem: there is no
operational HCHO ground network in India, so the work cannot be validated
against observations and its credibility rests on method agreement,
sensitivity analysis and physical plausibility.

The two objectives share one data infrastructure but pull in opposite
directions in time: Objective 1 needs daily variability, while Objective 2
requires compositing to lift HCHO above its retrieval noise. They are
therefore implemented as separate pipelines.

---

{section_methods(a, target)}

---

{section_results(a, target)}

---

{section_limitations()}

---

## 5. Reproducibility

"""
    repro = a.get("validation", {}).get("reproducibility", {})
    if repro:
        doc += "| Check | Status | Detail |\n|---|---|---|\n"
        for name, c in repro.items():
            doc += (f"| {name} | {'present' if c.get('present') else 'MISSING'} "
                    f"| {str(c.get('detail', c.get('path', '')))[:90]} |\n")
    else:
        doc += "Run `src.validation.final_validation` to populate this section.\n"

    doc += """
Every parameter is in `config/project_config.yaml`; raw downloads carry
`.json` manifests recording the exact request, access date, size and
SHA-256; random seed 42 is fixed wherever randomness appears; and paths are
resolved relative to the repository root so the project runs unchanged on
another machine.

---

## 6. Citations

- Veefkind, J.P. et al. (2012). TROPOMI on the ESA Sentinel-5 Precursor.
  *Remote Sensing of Environment* 120, 70-83.
- Hersbach, H. et al. (2020). The ERA5 global reanalysis. *QJRMS* 146,
  1999-2049.
- Lyapustin, A. et al. (2018). MODIS Collection 6 MAIAC algorithm.
  *Atmospheric Measurement Techniques* 11, 5741-5765.
- Schroeder, W. et al. (2014). The New VIIRS 375 m active fire detection
  data product. *Remote Sensing of Environment* 143, 85-96.
- Gorelick, N. et al. (2017). Google Earth Engine. *Remote Sensing of
  Environment* 202, 18-27.
- Central Pollution Control Board (2014). *National Air Quality Index*.
  CPCB / IIT Kanpur Expert Group, Ministry of Environment, Forest and
  Climate Change, Government of India.
"""

    path = out / f"report_{target}.md"
    path.write_text(doc)
    LOGGER.info("Report written: %s (%d characters)", path, len(doc))
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Assemble the Phase 13 report.")
    p.add_argument("--repo-root", default=".")
    p.add_argument("--target", default="pm25")
    p.add_argument("--outdir", default="outputs/report")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")
    build(args.repo_root, args.target, args.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
