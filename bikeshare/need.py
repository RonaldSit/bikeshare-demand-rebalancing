"""Reference implementation of the overnight targets (mirrors dbt int_station_day_need).

Kept in Python so the definition is unit-tested on hand-made examples and the warehouse
model can be checked against it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def day_need(departures: np.ndarray, arrivals: np.ndarray) -> tuple[int, int]:
    """Bikes and empty docks a station must hold at the start of the day.

    With hourly departures d_t and arrivals a_t, the stock after hour t is
    start - cumsum(d - a)_t. It never goes below zero iff start >= max(cumsum), and never
    exceeds capacity iff capacity - start >= -min(cumsum). Both floored at zero.
    """
    cum = np.cumsum(np.asarray(departures, int) - np.asarray(arrivals, int))
    if len(cum) == 0:
        return 0, 0
    return int(max(0, cum.max())), int(max(0, -cum.min()))


def need_table(hourly: pd.DataFrame, day_start_hour: int = 4) -> pd.DataFrame:
    """station-hour rows (station_id, ts_hour, departures, arrivals) -> station x operating day."""
    h = hourly.sort_values(["station_id", "ts_hour"]).copy()
    h["op_date"] = (h["ts_hour"] - pd.Timedelta(hours=day_start_hour)).dt.normalize()
    rows = []
    for (s, d), g in h.groupby(["station_id", "op_date"], sort=True):
        b, k = day_need(g["departures"].to_numpy(), g["arrivals"].to_numpy())
        rows.append((s, d, int(g["departures"].sum()), int(g["arrivals"].sum()), b, k))
    return pd.DataFrame(rows, columns=["station_id", "op_date", "departures", "arrivals",
                                       "bikes_needed", "docks_needed"])
