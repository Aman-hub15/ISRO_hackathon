import numpy as np, pandas as pd, xarray as xr
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(7)

times = pd.date_range("2023-01-01", periods=24, freq="MS")
lats = np.arange(21.5, 32.0, 0.25)
lons = np.arange(72.5, 89.0, 0.25)

LAT, LON = np.meshgrid(lats, lons, indexing="ij")
burn = ((LAT > 29.5) & (LAT < 32.0) & (LON > 73.8) & (LON < 76.9)).astype(float)

hcho = np.zeros((len(times), len(lats), len(lons)))
obs  = np.zeros_like(hcho)
for i, t in enumerate(times):
    doy = t.dayofyear
    biogenic = 8e15 * (1 + 0.45 * np.cos(2*np.pi*(doy-200)/365))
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

hours = pd.date_range("2023-10-01", "2023-11-30 23:00", freq="h")
e_lats = np.arange(21.0, 32.25, 0.25)[::-1]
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
