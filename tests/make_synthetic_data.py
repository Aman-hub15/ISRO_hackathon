"""
make_synthetic_data.py - Generate synthetic inputs to exercise the pipeline
BEFORE your real data has arrived.

WHY THIS EXISTS
---------------
CPCB downloading takes 12-18 hours of manual clicking for Tier 1. This script
lets you verify that build_master -> engineer -> run_eda -> run_gate -> train
all work end to end today, so that when the real data lands you are debugging
DATA rather than CODE.

The synthetic data is constructed so the physics is RECOVERABLE:
    pm25 ~ base * winter_cycle * (700/blh)^0.45 * lognormal_noise
    aod  ~ pm25 * blh / 90000  * lognormal_noise
so aod/blh should correlate with pm25, exactly as the real mechanism predicts.
Satellite columns are 50% missing to mimic cloud loss. Fire is confined to
Punjab/Haryana with an Oct-Nov peak, and is written SPARSELY so the zero-fill
asymmetry is exercised.

no2_col is deliberately PURE NOISE, so the validation gate's
"no2_col vs no2 >= 0.35" check correctly FAILS. That is the gate working.

WARNING: THIS IS NOT REAL DATA. Delete data/processed/* and outputs/* before
loading your real downloads, or run with --outdir to keep them separate.

Usage
-----
    python tests/make_synthetic_data.py
    make tier0           # then run the chain against it

Outputs (overwrites!)
    data/processed/cpcb_daily.csv
    data/processed/era5_station_daily.csv
    data/raw/gee/satellite_features_stations_daily_r10000m.csv
    data/raw/fire/fire_station_features_2023-10-01_2024-01-31.csv
"""
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # repository root
rng = np.random.default_rng(42)
stations = pd.read_csv(ROOT / "data/raw/cpcb/stations.csv")
sids = stations["station_id"].tolist()
dates = pd.date_range("2023-10-01", "2024-01-31", freq="D")

# CPCB daily with physically coherent structure
rows = []
for s in sids:
    base = rng.uniform(70, 180)
    for d in dates:
        doy = d.dayofyear
        winter = 1.0 + 0.8 * np.cos(2*np.pi*(doy-15)/365)
        blh = rng.uniform(180, 1400)
        pm25 = base * winter * (700/blh)**0.45 * rng.lognormal(0, 0.22)
        rows.append({"station_id": s, "date": d.date(),
                     "pm25": pm25, "pm25_n_hours": rng.integers(16, 25),
                     "pm10": pm25 * rng.uniform(1.6, 2.4),
                     "pm10_n_hours": rng.integers(16, 25),
                     "no2": rng.uniform(18, 75) * winter,
                     "no2_n_hours": rng.integers(16, 25),
                     "co": rng.uniform(0.7, 3.4) * winter,
                     "co_n_windows": rng.integers(8, 18),
                     "o3": rng.uniform(25, 85),
                     "o3_n_windows": rng.integers(8, 18),
                     "pm25_overpass": pm25 / rng.uniform(1.15, 1.5),
                     "no2_overpass": rng.uniform(18, 75) * winter,
                     "_blh": blh})
cpcb = pd.DataFrame(rows)
blh_truth = cpcb[["station_id","date","_blh"]].copy()
cpcb.drop(columns=["_blh"]).to_csv(ROOT/"data/processed/cpcb_daily.csv", index=False)

# ERA5 using the SAME blh so the physics is recoverable
era5 = blh_truth.rename(columns={"_blh":"blh_daily"})
era5["blh_min"] = era5["blh_daily"] * rng.uniform(0.15, 0.4, len(era5))
era5["blh_max"] = era5["blh_daily"] * rng.uniform(1.4, 2.6, len(era5))
era5["blh_overpass"] = era5["blh_daily"] * rng.uniform(1.1, 1.8, len(era5))
era5["t2m_daily"] = rng.uniform(285, 302, len(era5))
era5["t2m_overpass"] = era5["t2m_daily"] + rng.uniform(2, 7, len(era5))
era5["d2m_daily"] = era5["t2m_daily"] - rng.uniform(3, 14, len(era5))
era5["rh_daily"] = rng.uniform(42, 92, len(era5))
era5["sp_daily"] = rng.uniform(96000, 101500, len(era5))
era5["u10_daily"] = rng.normal(0, 2.4, len(era5))
era5["v10_daily"] = rng.normal(0, 2.4, len(era5))
era5["wind_speed_daily"] = np.sqrt(era5.u10_daily**2 + era5.v10_daily**2)
era5["wind_speed_max"] = era5["wind_speed_daily"] * rng.uniform(1.3, 2.2, len(era5))
era5["wind_dir_daily"] = rng.uniform(0, 360, len(era5))
era5["precip_mm_daily"] = np.where(rng.random(len(era5)) < 0.08, rng.exponential(4, len(era5)), 0.0)
era5["ssrd_daily"] = rng.uniform(1.0e7, 2.1e7, len(era5))
era5.to_csv(ROOT/"data/processed/era5_station_daily.csv", index=False)

# Satellite: AOD proportional to pm25*blh (so aod/blh recovers pm25), 50% missing
sat = cpcb[["station_id","date","pm25"]].merge(blh_truth, on=["station_id","date"])
n = len(sat)
sat["aod_055"] = sat["pm25"] * sat["_blh"] / 90000.0 * rng.lognormal(0, 0.3, n)
sat["aod_055_count"] = rng.integers(3, 110, n)
sat["no2_col"] = rng.uniform(3e15, 2.4e16, n)
sat["no2_col_count"] = rng.integers(5, 95, n)
sat["hcho_col"] = rng.uniform(5e15, 2.1e16, n)
sat["hcho_col_count"] = rng.integers(5, 95, n)
sat["co_col"] = rng.uniform(2.4e18, 5.1e18, n)
sat["co_col_count"] = rng.integers(5, 95, n)
for c in ["aod_055","no2_col","hcho_col","co_col"]:
    sat.loc[rng.random(n) < 0.5, c] = np.nan   # realistic cloud loss
sat = sat.drop(columns=["pm25","_blh"])
sat = sat.rename(columns={c: c+"_mean" for c in ["aod_055","no2_col","hcho_col","co_col"]})
ROOT.joinpath("data/raw/gee").mkdir(parents=True, exist_ok=True)
sat.to_csv(ROOT/"data/raw/gee/satellite_features_stations_daily_r10000m.csv", index=False)

# Fire: strong Oct-Nov peak, Punjab/Haryana only; sparse rows so zero-fill is exercised
fr = []
for s in sids:
    burning = s.startswith(("PB","HR"))
    for d in dates:
        doy = d.dayofyear
        peak = np.exp(-((doy-310)**2)/(2*14**2)) if burning else 0.0
        if peak < 0.02: continue
        base = peak * rng.uniform(200, 900)
        fr.append({"station_id": s, "date": d.date(),
                   "fire_count_50km": base*0.35, "fire_count_100km": base,
                   "fire_count_200km": base*2.3, "fire_frp_50km": base*3.1,
                   "fire_frp_100km": base*8.4, "fire_frp_200km": base*17.0})
pd.DataFrame(fr).to_csv(ROOT/"data/raw/fire/fire_station_features_2023-10-01_2024-01-31.csv", index=False)
print(f"synthetic inputs written: cpcb={len(cpcb)} era5={len(era5)} sat={len(sat)} fire={len(fr)}")
