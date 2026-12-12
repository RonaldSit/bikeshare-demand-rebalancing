import numpy as np
import pandas as pd

from bikeshare.need import day_need, need_table


def test_morning_outflow_station_needs_bikes_not_docks():
    # 5 bikes leave in the morning, 2 come back in the evening.
    dep = [0, 3, 2, 0, 0, 0]
    arr = [0, 0, 0, 0, 1, 1]
    assert day_need(dep, arr) == (5, 0)


def test_inflow_station_needs_docks():
    assert day_need([0, 0, 1], [4, 2, 0]) == (0, 6)


def test_round_trip_station_can_need_both():
    # Loses 3, then gains 7: must start with 3 bikes and 4 free docks.
    assert day_need([3, 0, 0], [0, 4, 3]) == (3, 4)


def test_order_matters_not_just_totals():
    assert day_need([2, 0], [0, 2]) == (2, 0)
    assert day_need([0, 2], [2, 0]) == (0, 2)


def test_need_table_uses_4am_operating_day():
    ts = pd.date_range("2024-06-03 00:00", "2024-06-04 23:00", freq="h")
    h = pd.DataFrame({"station_id": "s", "ts_hour": ts, "departures": 0, "arrivals": 0})
    h.loc[h.ts_hour == "2024-06-04 02:00", "departures"] = 5   # 02:00 belongs to the 3 June operating day
    t = need_table(h)
    row = t[t.op_date == "2024-06-03"].iloc[0]
    assert row.bikes_needed == 5 and row.departures == 5


def test_need_never_exceeds_flows_random():
    rng = np.random.default_rng(0)
    for _ in range(200):
        d, a = rng.poisson(2, 24), rng.poisson(2, 24)
        b, k = day_need(d, a)
        assert 0 <= b <= d.sum() and 0 <= k <= a.sum()
        assert -k <= (d.sum() - a.sum()) <= b
