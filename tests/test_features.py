import numpy as np
import pandas as pd

from bikeshare.features import add_daily_features, add_hourly_features, perturb_weather_daily


def hourly_grid(n_days=10, stations=("a", "b")):
    hours = pd.date_range("2024-05-01", periods=24 * n_days, freq="h")
    frames = []
    for i, s in enumerate(stations):
        frames.append(pd.DataFrame({"station_id": s, "ts_hour": hours,
                                    "departures": np.arange(len(hours)) + 1000 * i,
                                    "is_weekend": hours.dayofweek >= 5, "is_holiday": False}))
    return pd.concat(frames, ignore_index=True)


def test_hourly_lags_never_cross_stations_or_peek_ahead():
    df = add_hourly_features(hourly_grid())
    b = df[df.station_id == "b"].reset_index(drop=True)
    assert b.loc[:23, "lag24"].isna().all()                 # no history yet, not station a's values
    assert (b.loc[24:, "lag24"] == b.loc[24:, "departures"] - 24).all()
    assert (b.loc[168:, "lag168"] == b.loc[168:, "departures"] - 168).all()


def test_prev_day_total_is_yesterday_only():
    df = add_hourly_features(hourly_grid(n_days=3, stations=("a",)))
    day1 = np.arange(24).sum() + 0 * 24          # departures 0..23 on day 1 (station a starts at 0)
    day2 = df[df.ts_hour.dt.day == 2]
    assert (day2["prev_day_total"] == day1).all()
    assert df[df.ts_hour.dt.day == 1]["prev_day_total"].isna().all()


def test_same_hour_mean7_uses_previous_days():
    df = add_hourly_features(hourly_grid(n_days=9, stations=("a",)))
    row = df.iloc[24 * 8 + 5]                     # day 9, 05:00
    expected = np.mean([row.departures - 24 * k for k in range(1, 8)])
    assert row.same_hour_mean7 == expected


def test_daily_features_shift_by_one_day():
    days = pd.date_range("2024-05-01", periods=40, freq="D")
    d = pd.DataFrame({"station_id": "a", "op_date": days, "bikes_needed": np.arange(40),
                      "departures": 10, "arrivals": 8, "net_out": 2, "is_weekend": False, "is_holiday": False})
    f = add_daily_features(d, "bikes_needed")
    assert f.loc[10, "need_lag1"] == 9 and f.loc[10, "need_lag7"] == 3
    assert f.loc[10, "need_mean7"] == np.mean(np.arange(3, 10))
    assert f.loc[30, "need_same_dow_mean4"] == np.mean([23, 16, 9, 2])


def test_weather_perturbation_is_seeded_and_keeps_rows():
    d = pd.DataFrame({"temp_mean_c": [10.0] * 200, "temp_max_c": [14.0] * 200,
                      "precip_mm": [0.0, 8.0] * 100, "wind_mean_ms": [4.0] * 200})
    a, b = perturb_weather_daily(d, seed=1), perturb_weather_daily(d, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 200 and (a["precip_mm"] >= 0).all()
    assert abs((a["temp_mean_c"] - 10).std() - 1.8) < 0.4
