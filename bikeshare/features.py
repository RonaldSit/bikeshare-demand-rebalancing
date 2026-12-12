"""Leakage-safe features for the two forecasts.

Every feature for a target period uses only information available when the plan is made:

* hourly forecast for calendar day D is issued at 00:00 of D, so it may use flows up to the
  end of D-1 (lags of 24 hours or more) and the weather forecast for D;
* the overnight station plan for operating day D (04:00 D to 03:59 D+1) is made before
  04:00 of D, so it may use complete operating days up to D-1 and the weather forecast for D.

Weather "forecasts" are the observed weather (a perfect forecast); the robustness section
adds realistic forecast error to measure how much that flatters the models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOURLY_FEATURES = [
    "hour_of_day", "day_of_week", "is_weekend", "is_holiday", "day_of_year",
    "lag24", "lag168", "same_hour_mean7", "prev_day_total", "station_hour_profile",
    "temp_c", "wind_ms", "day_precip_mm", "day_snow_mm",
]
HOURLY_WEATHER = ["temp_c", "wind_ms", "day_precip_mm", "day_snow_mm"]

DAILY_FEATURES = [
    "day_of_week", "is_weekend", "is_holiday", "day_of_year",
    "need_lag1", "need_lag7", "need_mean7", "need_mean28", "need_same_dow_mean4",
    "dep_mean7", "arr_mean7", "net_mean7",
    "temp_mean_c", "temp_max_c", "precip_mm", "snow_mm", "wind_mean_ms",
]
DAILY_WEATHER = ["temp_mean_c", "temp_max_c", "precip_mm", "snow_mm", "wind_mean_ms"]


def _nanmean_rows(a: np.ndarray) -> np.ndarray:
    """Row mean ignoring NaN; NaN (not a warning) when a row has no values yet."""
    n = np.sum(~np.isnan(a), axis=1)
    total = np.nansum(a, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, total / np.maximum(n, 1), np.nan)


def _group_shift(df: pd.DataFrame, col: str, periods: int, by: str = "station_id") -> pd.Series:
    return df.groupby(by, sort=False)[col].shift(periods)


def add_hourly_features(df: pd.DataFrame, target: str = "departures") -> pd.DataFrame:
    """Expects one city's zero-filled station-hour grid sorted by (station_id, ts_hour)."""
    df = df.sort_values(["station_id", "ts_hour"]).reset_index(drop=True).copy()
    g = df.groupby("station_id", sort=False)[target]
    df["lag24"] = g.shift(24)
    df["lag168"] = g.shift(168)
    # Same clock hour on each of the previous 7 days.
    lags = np.column_stack([g.shift(24 * k).to_numpy(dtype=float) for k in range(1, 8)])
    df["same_hour_mean7"] = _nanmean_rows(lags)
    # Total of the previous calendar day (known at 00:00 of D).
    df["_day"] = df["ts_hour"].dt.normalize()
    daily = df.groupby(["station_id", "_day"], sort=False)[target].sum().rename("day_total").reset_index()
    daily = daily.sort_values(["station_id", "_day"])
    daily["prev_day_total"] = daily.groupby("station_id")["day_total"].shift(1)
    df = df.merge(daily[["station_id", "_day", "prev_day_total"]], on=["station_id", "_day"], how="left")
    df = df.drop(columns=["_day"])
    df["day_of_year"] = df["ts_hour"].dt.dayofyear
    for c in ("is_weekend", "is_holiday"):
        df[c] = df[c].astype(int)
    return df


def station_hour_profile(train: pd.DataFrame, target: str = "departures") -> pd.DataFrame:
    """Mean of the target by station x hour x weekend flag, computed on training rows only."""
    prof = (train.groupby(["station_id", "hour_of_day", "is_weekend"])[target].mean()
            .rename("station_hour_profile").reset_index())
    return prof


def add_daily_features(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Expects one city's station-day table sorted by (station_id, op_date)."""
    df = df.sort_values(["station_id", "op_date"]).reset_index(drop=True).copy()
    g = df.groupby("station_id", sort=False)[target]
    df["need_lag1"] = g.shift(1)
    df["need_lag7"] = g.shift(7)
    df["need_mean7"] = g.transform(lambda s: s.shift(1).rolling(7, min_periods=5).mean())
    df["need_mean28"] = g.transform(lambda s: s.shift(1).rolling(28, min_periods=20).mean())
    same = np.column_stack([g.shift(7 * k).to_numpy(dtype=float) for k in range(1, 5)])
    df["need_same_dow_mean4"] = _nanmean_rows(same)
    for src, name in (("departures", "dep_mean7"), ("arrivals", "arr_mean7"), ("net_out", "net_mean7")):
        df[name] = df.groupby("station_id", sort=False)[src].transform(
            lambda s: s.shift(1).rolling(7, min_periods=5).mean())
    df["day_of_year"] = pd.to_datetime(df["op_date"]).dt.dayofyear
    for c in ("is_weekend", "is_holiday"):
        df[c] = df[c].astype(int)
    return df


def perturb_weather_daily(df: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """Simulate day-ahead weather forecast error on daily features.

    Temperature: N(0, 1.8 C) error (typical next-day max-temperature error).
    Precipitation: 20% of dry days get a false wet forecast (2 mm), 15% of wet days are
    missed, and amounts on correctly forecast wet days carry +-50% log-normal error.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    e = rng.normal(0, 1.8, len(out))
    out["temp_mean_c"] = out["temp_mean_c"] + e
    out["temp_max_c"] = out["temp_max_c"] + e
    wet = out["precip_mm"] > 0.5
    u = rng.uniform(size=len(out))
    p = out["precip_mm"].to_numpy(dtype=float) * np.exp(rng.normal(0, 0.5, len(out)))
    p = np.where(~wet & (u < 0.20), 2.0, p)
    p = np.where(wet & (u < 0.15), 0.0, p)
    out["precip_mm"] = p
    out["wind_mean_ms"] = np.maximum(out["wind_mean_ms"] + rng.normal(0, 1.0, len(out)), 0)
    return out


def perturb_weather_hourly(df: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """Same error model for the hourly table, applied consistently within each calendar day."""
    out = df.copy()
    days = out["ts_hour"].dt.normalize()
    uniq = pd.Index(days.unique())
    rng = np.random.default_rng(seed)
    temp_err = pd.Series(rng.normal(0, 1.8, len(uniq)), index=uniq)
    u = pd.Series(rng.uniform(size=len(uniq)), index=uniq)
    mult = pd.Series(np.exp(rng.normal(0, 0.5, len(uniq))), index=uniq)
    out["temp_c"] = out["temp_c"] + days.map(temp_err).to_numpy()
    p = out["day_precip_mm"].to_numpy(dtype=float) * days.map(mult).to_numpy()
    wet = out["day_precip_mm"].to_numpy() > 0.5
    uu = days.map(u).to_numpy()
    p = np.where(~wet & (uu < 0.20), 2.0, p)
    p = np.where(wet & (uu < 0.15), 0.0, p)
    out["day_precip_mm"] = p
    return out
