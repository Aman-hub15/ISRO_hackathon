from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

IST = "Asia/Kolkata"
NULL_TOKENS = ["None", "NA", "N/A", "-", "--", "", "NaN", "nan", "null", "NULL"]

CEILINGS = {"pm25": 1500.0, "pm10": 3000.0, "no2": 700.0,
            "so2": 700.0, "o3": 500.0, "nh3": 1000.0, "co": 60.0}

SENTINELS = {999.0, 9999.0, -999.0, -9999.0}

MEAN_24H = ("pm25", "pm10", "no2", "so2", "nh3")
MAX_8H = ("co", "o3")

OVERPASS_WINDOW_IST = (12, 15)

CANONICAL = {
    "pm2.5": "pm25", "pm25": "pm25", "pm2_5": "pm25",
    "pm10": "pm10",
    "no2": "no2", "so2": "so2", "co": "co",
    "ozone": "o3", "o3": "o3", "nh3": "nh3", "ammonia": "nh3",
}


def _canonical_name(column: str) -> str | None:
    key = column.lower().split("(")[0].strip().replace(" ", "")
    return CANONICAL.get(key)


def read_cpcb_file(path: str | Path, station_id: str) -> pd.DataFrame:
    path = Path(path)
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False,
                      encoding_errors="replace", on_bad_lines="skip")

    header_row = None
    for i in range(min(len(raw), 40)):
        cells = [str(c).strip().lower() for c in raw.iloc[i].tolist()]
        if any(c in ("from date", "date", "timestamp", "to date") for c in cells):
            header_row = i
            break
    if header_row is None:
        raise ValueError(f"Could not locate a header row in {path.name}")

    df = pd.read_csv(path, skiprows=header_row, na_values=NULL_TOKENS,
                     encoding_errors="replace", on_bad_lines="skip")
    df.columns = [str(c).strip() for c in df.columns]

    time_col = next((c for c in df.columns
                     if c.lower() in ("from date", "date", "timestamp")), None)
    if time_col is None:
        raise ValueError(f"No timestamp column found in {path.name}")

    df["timestamp_ist"] = pd.to_datetime(df[time_col], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["timestamp_ist"])

    keep: dict[str, pd.Series] = {}
    for col in df.columns:
        name = _canonical_name(col)
        if name and name not in keep:
            keep[name] = pd.to_numeric(df[col], errors="coerce")
    if not keep:
        raise ValueError(f"No recognised pollutant columns in {path.name}. "
                         f"Columns: {list(df.columns)}")

    out = pd.DataFrame(keep)
    out.insert(0, "timestamp_ist", df["timestamp_ist"].values)
    out.insert(0, "station_id", station_id)
    LOGGER.info("%s: %d raw records, pollutants %s", path.name, len(out), sorted(keep))
    return out


def quality_control(df: pd.DataFrame, stuck_run: int = 12) -> pd.DataFrame:
    df = df.sort_values(["station_id", "timestamp_ist"]).copy()

    before = len(df)
    df = df.drop_duplicates(subset=["station_id", "timestamp_ist"], keep="first")
    if len(df) < before:
        LOGGER.info("QC1 duplicates: removed %d rows", before - len(df))

    pollutants = [c for c in df.columns if c in CEILINGS]

    for pol in pollutants:
        series = df[pol]
        n0 = int(series.notna().sum())
        if n0 == 0:
            continue

        series = series.mask(series.isin(SENTINELS))
        n_sent = n0 - int(series.notna().sum())

        series = series.mask(series < 0)
        n_neg = n0 - n_sent - int(series.notna().sum())

        series = series.mask(series == 0)
        n_zero = n0 - n_sent - n_neg - int(series.notna().sum())

        series = series.mask(series > CEILINGS[pol])
        n_ceil = n0 - n_sent - n_neg - n_zero - int(series.notna().sum())

        grp = (series != series.shift()).cumsum()
        run_len = series.groupby([df["station_id"], grp]).transform("size")
        stuck = series.notna() & (run_len >= stuck_run)
        series = series.mask(stuck)
        n_stuck = int(stuck.sum())

        df[pol] = series
        removed = n_sent + n_neg + n_zero + n_ceil + n_stuck
        if removed:
            LOGGER.info("QC %-5s: %d/%d removed (sentinel %d, negative %d, zero %d, "
                        "ceiling %d, stuck %d)",
                        pol, removed, n0, n_sent, n_neg, n_zero, n_ceil, n_stuck)
    return df


def to_hourly(df: pd.DataFrame, min_sub_hourly: int = 3) -> pd.DataFrame:
    frames = []
    for station, grp in df.groupby("station_id"):
        g = grp.set_index("timestamp_ist").sort_index()
        pollutants = [c for c in g.columns if c in CEILINGS]
        if not pollutants:
            continue
        res = g[pollutants].resample("1h")
        means, counts = res.mean(), res.count()
        threshold = 1 if counts.max().max() <= 1 else min_sub_hourly
        hourly = means.where(counts >= threshold)
        hourly.insert(0, "station_id", station)
        frames.append(hourly.reset_index())
    if not frames:
        return pd.DataFrame(columns=["station_id", "timestamp_ist"])
    out = pd.concat(frames, ignore_index=True)
    LOGGER.info("Hourly series: %d station-hours", len(out))
    return out


def to_daily(df: pd.DataFrame, min_hours_24: int = 16,
             min_hours_8: int = 6, min_windows: int = 8) -> pd.DataFrame:
    frames = []
    for station, grp in df.groupby("station_id"):
        g = grp.set_index("timestamp_ist").sort_index()
        daily = pd.DataFrame(index=g.resample("1D").size().index)

        for pol in [p for p in MEAN_24H if p in g.columns]:
            res = g[pol].resample("1D")
            daily[pol] = res.mean().where(res.count() >= min_hours_24)
            daily[f"{pol}_n_hours"] = res.count()

        for pol in [p for p in MAX_8H if p in g.columns]:
            roll = g[pol].rolling(window=8, min_periods=min_hours_8).mean()
            res = roll.resample("1D")
            daily[pol] = res.max().where(res.count() >= min_windows)
            daily[f"{pol}_n_windows"] = res.count()

        daily.insert(0, "station_id", station)
        frames.append(daily.reset_index().rename(columns={"timestamp_ist": "date"}))

    if not frames:
        return pd.DataFrame(columns=["station_id", "date"])

    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.date
    pol_cols = [c for c in out.columns if c in CEILINGS]
    out = out.dropna(subset=pol_cols, how="all")
    LOGGER.info("Daily series: %d station-days across %d stations",
                len(out), out["station_id"].nunique())
    return out


def overpass_window_daily(df: pd.DataFrame,
                          window: tuple[int, int] = OVERPASS_WINDOW_IST,
                          min_hours: int = 2) -> pd.DataFrame:
    lo, hi = window
    frames = []

    for station, grp in df.groupby("station_id"):
        g = grp.set_index("timestamp_ist").sort_index()
        pollutants = [c for c in g.columns if c in CEILINGS]
        if not pollutants:
            continue

        sel = g[(g.index.hour >= lo) & (g.index.hour < hi)]
        if sel.empty:
            LOGGER.warning("%s: no data inside the %02d:00-%02d:00 IST window.",
                           station, lo, hi)
            continue

        res = sel[pollutants].resample("1D")
        means, counts = res.mean(), res.count()
        out = means.where(counts >= min_hours)
        out = out.rename(columns={c: f"{c}_overpass" for c in pollutants})
        for c in pollutants:
            out[f"{c}_overpass_n_hours"] = counts[c]

        out.insert(0, "station_id", station)
        frames.append(out.reset_index().rename(columns={"timestamp_ist": "date"}))

    if not frames:
        LOGGER.error("No overpass-window data produced for any station.")
        return pd.DataFrame(columns=["station_id", "date"])

    result = pd.concat(frames, ignore_index=True)
    result["date"] = pd.to_datetime(result["date"]).dt.date
    value_cols = [c for c in result.columns if c.endswith("_overpass")]
    result = result.dropna(subset=value_cols, how="all")
    LOGGER.info("Overpass-window aggregates: %d station-days, %d pollutants.",
                len(result), len(value_cols))
    return result


def process_directory(indir: str | Path, out_csv: str | Path,
                      station_from_filename: bool = True,
                      include_overpass: bool = True,
                      stuck_run: int = 12) -> pd.DataFrame:
    indir = Path(indir)
    files = sorted(list(indir.glob("*.csv")) + list(indir.glob("*.xlsx")))
    files = [f for f in files if f.name not in ("stations.csv", "download_log.csv")]
    if not files:
        raise FileNotFoundError(f"No CPCB files in {indir}")

    frames = []
    for f in files:
        station = f.stem.split("_")[0] if station_from_filename else "UNKNOWN"
        try:
            frames.append(read_cpcb_file(f, station))
        except ValueError as exc:
            LOGGER.error("Skipping %s: %s", f.name, exc)

    if not frames:
        raise RuntimeError("No CPCB file could be parsed.")

    raw = pd.concat(frames, ignore_index=True)
    hourly = to_hourly(quality_control(raw, stuck_run=stuck_run))
    daily = to_daily(hourly)

    if include_overpass:
        overpass = overpass_window_daily(hourly)
        if not overpass.empty:
            daily = daily.merge(overpass, on=["station_id", "date"], how="left")
            LOGGER.info("Merged overpass-window columns; table now %d columns.",
                        daily.shape[1])

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out_csv, index=False)
    LOGGER.info("Wrote %s (%d rows, %d columns).", out_csv, len(daily), daily.shape[1])
    return daily


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Clean and aggregate CPCB CAAQMS data.")
    p.add_argument("--indir", default="data/raw/cpcb")
    p.add_argument("--out", default="data/processed/cpcb_daily.csv")
    p.add_argument("--stuck-run", type=int, default=12,
                   help="Identical consecutive RECORDS flagged as a stuck sensor "
                        "(12 for 15-minute data, 6 for hourly).")
    p.add_argument("--no-overpass", action="store_true")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")
    process_directory(args.indir, args.out,
                      include_overpass=not args.no_overpass,
                      stuck_run=args.stuck_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
