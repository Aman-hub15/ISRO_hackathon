"""
make_synthetic_hcho.py - Synthetic HCHO + fire + ERA5 for Phases 8-10.

WHY: Objective 2 has NO ground truth, so the only way to know the detection
pipeline works is to give it data with a KNOWN embedded hotspot and check
that it finds it.

THE SYNTHETIC TRUTH
-------------------
  biogenic seasonal cycle   everywhere, temperature-driven   <- CONFOUNDER
  burning enhancement       Punjab/Haryana box, Oct-Nov only <- REAL SIGNAL
  burning box               29.5-32.0 N, 73.8-76.9 E
  t2m in the ERA5 shares the biogenic cycle's phase, so a partial
  correlation controlling for t2m should remove the confound and keep
  the signal.

A correct pipeline must therefore:
  * detect hotspots INSIDE the box, in Oct-Nov
  * find NO fire-HCHO association over Reference_Thar
  * report r_partial(raw) high in Punjab/Haryana

WHAT THIS CAUGHT (see docs/VERIFICATION_PHASES_7_13.md)
  1. composite() masked every cell when fed already-monthly grids
  2. the TEMPORAL anomaly absorbs a recurring source: detection inside the
     true box fell to 4%, and the fire correlation collapsed to ~0
  3. a Python bool cannot be written as a netCDF attribute

Usage
-----
    python tests/make_synthetic_hcho.py
    # then see docs/VERIFICATION_PHASES_7_13.md for the checks to run

WARNING: NOT REAL DATA. Delete data/intermediate/*synth* and
data/raw/fire/fire_grid_synth.csv before loading your real downloads.
"""
import numpy as np, pandas as pd, xarray as xr
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # repository root
rng = np.random.default_rng(7)

# 24 monthly periods, 0.25 deg grid over the IGP
times = pd.date_range("2023-01-01", periods=24, freq="MS")
lats = np.arange(21.5, 32.0, 0.25)
lons = np.arange(72.5, 89.0, 0.25)

LAT, LON = np.meshgrid(lats, lons, indexing="ij")
# Punjab/Haryana burning box -> a real embedded hotspot
burn = ((LAT > 29.5) & (LAT < 32.0) & (LON > 73.8) & (LON < 76.9)).astype(float)

hcho = np.zeros((len(times), len(lats), len(lons)))
obs  = np.zeros_like(hcho)
for i, t in enumerate(times):
    doy = t.dayofyear
    # Biogenic seasonal cycle - the CONFOUNDER, present everywhere
    biogenic = 8e15 * (1 + 0.45 * np.cos(2*np.pi*(doy-200)/365))
    # Burning enhancement, Oct-Nov only, in the burning box only
    burn_amp = 9e15 if t.month in (10, 11) else 0.0
    hcho[i] = biogenic + burn_amp * burn + rng.normal(0, 1.1e15, LAT.shape)
    obs[i]  = rng.integers(10, 40, LAT.shape)

ds = xr.Dataset(
    {"hcho": (("time","latitude","longitude"), hcho),
     "obs_count": (("time","latitude","longitude"), obs)},
    coords={"time": times, "latitude": lats, "longitude": lons})
ds["hcho"].attrs = {"units": "molec cm-2"}
inter = ROOT/"data/intermediate"; inter.mkdir(parents=True, exist_ok=True)
ds.to_netcdf(inter/"hcho_raw_synth.nc")

# Fire grid: Punjab/Haryana, Oct-Nov peak, written sparsely
rows = []
for t in times:
    if t.month not in (10, 11): continue
    for la in lats[::2]:
        for lo in lons[::2]:
            if not (29.5 < la < 32.0 and 73.8 < lo < 76.9): continue
            n = rng.integers(40, 300)
            rows.append({"date": t.date(), "latitude": round(float(la),4),
                         "longitude": round(float(lo),4), "fire_count": int(n),
                         "frp_sum": float(n*7.5), "frp_mean": 7.5})
fire = pd.DataFrame(rows)
(ROOT/"data/raw/fire").mkdir(parents=True, exist_ok=True)
fire.to_csv(ROOT/"data/raw/fire/fire_grid_synth.csv", index=False)

# ERA5: hourly, one month, with t2m correlated to the biogenic cycle
hours = pd.date_range("2023-10-01", "2023-11-30 23:00", freq="h")
e_lats = np.arange(21.0, 32.25, 0.25)[::-1]   # ERA5 stores descending
e_lons = np.arange(72.0, 89.25, 0.25)
shape = (len(hours), len(e_lats), len(e_lons))
doy_h = hours.dayofyear.values[:, None, None]
hour_h = hours.hour.values[:, None, None]
era5 = xr.Dataset({
    "t2m": (("time","latitude","longitude"),
            293 + 6*np.cos(2*np.pi*(doy_h-200)/365) + 4*np.sin(2*np.pi*hour_h/24)
            + rng.normal(0,1.2,shape)),
    "d2m": (("time","latitude","longitude"), 285 + rng.normal(0,2,shape)),
    "sp":  (("time","latitude","longitude"), 99500 + rng.normal(0,300,shape)),
    "u10": (("time","latitude","longitude"), -2.5 + rng.normal(0,1.5,shape)),
    "v10": (("time","latitude","longitude"), -1.2 + rng.normal(0,1.5,shape)),
    "blh": (("time","latitude","longitude"),
            np.clip(600 + 700*np.sin(np.pi*hour_h/24) + rng.normal(0,120,shape), 60, None)),
    "tp":  (("time","latitude","longitude"), np.abs(rng.normal(0,0.0002,shape))),
    "ssrd":(("time","latitude","longitude"), np.abs(rng.normal(1.2e6,3e5,shape))),
}, coords={"time": hours, "latitude": e_lats, "longitude": e_lons})
d = ROOT/"data/raw/meteorology/era5_synth"; d.mkdir(parents=True, exist_ok=True)
for ym, grp in era5.groupby("time.month"):
    grp.to_netcdf(d/f"era5_single_levels_2023{ym:02d}.nc")

print(f"HCHO {dict(ds.sizes)}  fire rows {len(fire)}  era5 {dict(era5.sizes)}")
