"""NOAA weather -> hourly and daily weather per city (parquet).

Sources (both public domain, served from NOAA's open-data mirror on AWS):

* ISD-Lite hourly observations (temperature, wind) — fixed-width text, times in UTC.
* GHCN-Daily station summaries (precipitation, snowfall) — daily totals in local days.

Hourly precipitation is reported reliably at Central Park but only in 6-hour blocks in
Toronto, so the models use daily precipitation for both cities to keep them comparable.

Usage::

    python -m bikeshare.weather --city nyc --raw data/raw/weather --out data/interim/nyc
"""
from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from bikeshare import CITIES, YEAR

ISD_LITE_COLUMNS = [
    "year", "month", "day", "hour", "temp_c10", "dew_c10", "slp_hpa10",
    "wind_dir", "wind_ms10", "sky", "precip_1h_mm10", "precip_6h_mm10",
]


def read_isd_lite(path: Path, tz: str) -> pd.DataFrame:
    """Parse one ISD-Lite file into local-time hourly temperature and wind."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        df = pd.read_csv(fh, sep=r"\s+", header=None, names=ISD_LITE_COLUMNS)
    df = df.replace(-9999, np.nan)
    ts_utc = pd.to_datetime(df[["year", "month", "day", "hour"]]).dt.tz_localize("UTC")
    out = pd.DataFrame({
        "ts_hour": ts_utc.dt.tz_convert(tz).dt.tz_localize(None),
        "temp_c": df["temp_c10"] / 10.0,
        "wind_ms": df["wind_ms10"] / 10.0,
    })
    # Fall-back DST hour appears twice in local time; keep the mean.
    return out.groupby("ts_hour", as_index=False).mean()


def read_ghcn_daily(path: Path, year: int) -> pd.DataFrame:
    """GHCN-Daily long CSV -> one row per day with precipitation and snowfall in mm."""
    df = pd.read_csv(path, dtype={"ID": str, "DATE": str, "ELEMENT": str, "Q_FLAG": str},
                     usecols=["DATE", "ELEMENT", "DATA_VALUE", "Q_FLAG"])
    df = df[df["DATE"].str.startswith(str(year)) & df["Q_FLAG"].isna()]
    wide = df.pivot_table(index="DATE", columns="ELEMENT", values="DATA_VALUE", aggfunc="first")
    out = pd.DataFrame({"date": pd.to_datetime(wide.index, format="%Y%m%d")})
    out["precip_mm"] = (wide["PRCP"].to_numpy() / 10.0) if "PRCP" in wide else np.nan  # tenths of mm
    out["snow_mm"] = wide["SNOW"].to_numpy() if "SNOW" in wide else np.nan               # mm
    return out


def build(city: str, raw_dir: Path, out_dir: Path, year: int = YEAR) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = CITIES[city]
    hourly_files = sorted(raw_dir.glob(f"{cfg['isd_station']}-*.gz"))
    if not hourly_files:
        raise SystemExit(f"no ISD-Lite files for {cfg['isd_station']} in {raw_dir}")
    hourly = pd.concat([read_isd_lite(p, cfg["tz"]) for p in hourly_files])
    grid = pd.DataFrame({"ts_hour": pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")})
    hourly = grid.merge(hourly.groupby("ts_hour", as_index=False).mean(), on="ts_hour", how="left")
    hourly["imputed"] = hourly["temp_c"].isna()
    # Short gaps: time interpolation (gaps are a few hours at most in 2024).
    hourly = hourly.set_index("ts_hour")
    hourly[["temp_c", "wind_ms"]] = hourly[["temp_c", "wind_ms"]].interpolate(method="time", limit_direction="both")
    hourly = hourly.reset_index()

    daily = read_ghcn_daily(raw_dir / f"ghcn-{cfg['ghcn_station']}.csv", year)
    days = pd.DataFrame({"date": pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")})
    daily = days.merge(daily, on="date", how="left")
    daily["precip_missing"] = daily["precip_mm"].isna()
    # Missing precipitation days are rare (Toronto: 8 of 366); treat as dry and keep the flag.
    daily["precip_mm"] = daily["precip_mm"].fillna(0.0)
    daily["snow_mm"] = daily["snow_mm"].fillna(0.0)
    agg = hourly.assign(date=hourly["ts_hour"].dt.normalize()).groupby("date").agg(
        temp_mean_c=("temp_c", "mean"), temp_max_c=("temp_c", "max"), wind_mean_ms=("wind_ms", "mean"))
    daily = daily.merge(agg.reset_index(), on="date", how="left")
    daily.insert(0, "city", city)
    hourly.insert(0, "city", city)
    out_dir.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(out_dir / "weather_hourly.parquet", index=False)
    daily.to_parquet(out_dir / "weather_daily.parquet", index=False)
    return hourly, daily


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=sorted(CITIES))
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    h, d = build(a.city, a.raw, a.out)
    print(a.city, "hourly rows", len(h), "imputed", int(h["imputed"].sum()),
          "| days", len(d), "precip missing", int(d["precip_missing"].sum()),
          "| total precip mm", round(d["precip_mm"].sum(), 1))


if __name__ == "__main__":
    main()
