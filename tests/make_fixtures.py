"""Generate small synthetic raw files in both publishers' formats for CI.

Real raw data is several GB and is never committed, so CI builds the whole pipeline on
synthetic files that copy the real layouts: Citi Bike CSVs (ISO timestamps, decimal station
ids, coordinates) and Bike Share Toronto CSVs inside a zip (US-style timestamps, a
double-spaced 'Trip  Duration' header, no coordinates), plus NOAA ISD-Lite and GHCN-Daily
weather files. Demand follows a commuter pattern and drops on rainy and cold days, so the
statistics have something real to find.

Usage: python tests/make_fixtures.py --out /tmp/fixtures
"""
from __future__ import annotations

import argparse
import gzip
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

YEAR = 2024
STATIONS = {
    "nyc": [("6140.05", "W 21 St & 6 Ave", 40.7417, -73.9941), ("5788.13", "Lafayette St & E 8 St", 40.7302, -73.9909),
            ("6822.09", "1 Ave & E 68 St", 40.7650, -73.9582), ("4846.01", "Clinton St & Joralemon St", 40.6925, -73.9932),
            ("6331.01", "W 31 St & 7 Ave", 40.7492, -73.9916), ("5329.03", "West St & Chambers St", 40.7175, -74.0132)],
    "toronto": [("7076", "York St / Queens Quay W", None, None), ("7033", "Union Station", None, None),
                ("7016", "Bay St / Queens Quay W", None, None), ("7203", "Bathurst St / Queens Quay W", None, None),
                ("7171", "Ontario Place Blvd", None, None), ("7059", "Front St W / Blue Jays Way", None, None)],
}


def synthetic_weather(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    hours = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31 23:00", freq="h")
    doy = hours.dayofyear.to_numpy()
    temp = 11 - 13 * np.cos(2 * np.pi * (doy - 15) / 366) + 4 * np.sin(2 * np.pi * (hours.hour.to_numpy() - 9) / 24)
    temp = temp + rng.normal(0, 2, len(hours))
    hourly = pd.DataFrame({"ts": hours, "temp": temp, "wind": np.abs(rng.normal(4, 2, len(hours)))})
    days = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31", freq="D")
    wet = rng.uniform(size=len(days)) < 0.3
    precip = np.where(wet, rng.gamma(1.2, 6, len(days)), 0.0)
    daily = pd.DataFrame({"date": days, "precip_mm": precip})
    return hourly, daily


def write_isd_lite(hourly: pd.DataFrame, path: Path) -> None:
    lines = []
    for r in hourly.itertuples():
        t = r.ts + pd.Timedelta(hours=5)  # rough local -> UTC
        lines.append(f"{t.year:4d} {t.month:02d} {t.day:02d} {t.hour:02d} {int(r.temp * 10):5d} {-9999:5d} "
                     f"{10150:5d} {180:5d} {int(r.wind * 10):5d} {-9999:5d} {-9999:5d} {-9999:5d}")
    with gzip.open(path, "wt") as fh:
        fh.write("\n".join(lines) + "\n")


def write_ghcn(daily: pd.DataFrame, station: str, path: Path) -> None:
    rows = [f"{station},{d:%Y%m%d},PRCP,{int(round(p * 10))},,,X," for d, p in zip(daily["date"], daily["precip_mm"])]
    path.write_text("ID,DATE,ELEMENT,DATA_VALUE,M_FLAG,Q_FLAG,S_FLAG,OBS_TIME\n" + "\n".join(rows) + "\n")


def synthetic_trips(city: str, hourly_w: pd.DataFrame, daily_w: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    st = STATIONS[city]
    hours = hourly_w["ts"]
    precip = hourly_w["ts"].dt.normalize().map(daily_w.set_index("date")["precip_mm"]).to_numpy()
    h = hours.dt.hour.to_numpy()
    weekend = hours.dt.dayofweek.to_numpy() >= 5
    shape = np.where(weekend, np.exp(-((h - 14) ** 2) / 18), np.exp(-((h - 8) ** 2) / 3) + np.exp(-((h - 17.5) ** 2) / 4))
    level = np.exp(0.05 * hourly_w["temp"].to_numpy() - 0.04 * precip)
    rows = []
    for i, (sid, name, lat, lng) in enumerate(st):
        lam = (0.4 + 0.25 * i) * (0.2 + 2.0 * shape) * level
        n = rng.poisson(lam)
        idx = np.repeat(np.arange(len(hours)), n)
        start = hours.to_numpy()[idx] + rng.integers(0, 3600, len(idx)).astype("timedelta64[s]")
        dur = rng.integers(120, 2400, len(idx))
        # Morning trips flow towards the first half of the stations (a "downtown" imbalance).
        dest = np.where(h[idx] < 12, rng.integers(0, 3, len(idx)), rng.integers(0, len(st), len(idx)))
        dest = np.where(dest == i, (dest + 1) % len(st), dest)
        rows.append(pd.DataFrame({"start_i": i, "end_i": dest, "start": start,
                                  "end": start + dur.astype("timedelta64[s]"), "dur": dur}))
    t = pd.concat(rows, ignore_index=True)
    # A few rows each ingestion filter should drop.
    t.loc[t.sample(5, random_state=1).index, "dur"] = 30
    t["end"] = np.where(t["dur"] == 30, t["start"] + pd.Timedelta(seconds=30), t["end"])
    return t


def write_nyc(t: pd.DataFrame, out: Path, rng: np.random.Generator) -> None:
    st = STATIONS["nyc"]
    df = pd.DataFrame({
        "ride_id": [f"{x:016X}" for x in rng.integers(0, 2**62, len(t))],
        "rideable_type": rng.choice(["classic_bike", "electric_bike"], len(t)),
        "started_at": pd.to_datetime(t["start"]).dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3],
        "ended_at": pd.to_datetime(t["end"]).dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3],
        "start_station_name": [st[i][1] for i in t["start_i"]], "start_station_id": [st[i][0] for i in t["start_i"]],
        "end_station_name": [st[i][1] for i in t["end_i"]], "end_station_id": [st[i][0] for i in t["end_i"]],
        "start_lat": [st[i][2] for i in t["start_i"]], "start_lng": [st[i][3] for i in t["start_i"]],
        "end_lat": [st[i][2] for i in t["end_i"]], "end_lng": [st[i][3] for i in t["end_i"]],
        "member_casual": rng.choice(["member", "casual"], len(t)),
    })
    df.loc[df.sample(7, random_state=2).index, "end_station_id"] = ""   # dockless e-bike ends
    out.mkdir(parents=True, exist_ok=True)
    month = pd.to_datetime(t["start"]).dt.month
    for m, g in df.groupby(month):
        g.to_csv(out / f"2024{m:02d}-citibike-tripdata.csv", index=False)


def write_toronto(t: pd.DataFrame, out: Path, rng: np.random.Generator) -> None:
    st = STATIONS["toronto"]
    df = pd.DataFrame({
        "Trip Id": np.arange(len(t)) + 26682000,
        "Trip  Duration": t["dur"].to_numpy(),
        "Start Station Id": [st[i][0] for i in t["start_i"]],
        "Start Time": pd.to_datetime(t["start"]).dt.strftime("%m/%d/%Y %H:%M"),
        "Start Station Name": [st[i][1] for i in t["start_i"]],
        "End Station Id": [st[i][0] for i in t["end_i"]],
        "End Time": pd.to_datetime(t["end"]).dt.strftime("%m/%d/%Y %H:%M"),
        "End Station Name": [st[i][1] for i in t["end_i"]],
        "Bike Id": rng.integers(1, 7000, len(t)),
        "User Type": rng.choice(["Annual Member", "Casual Member"], len(t)),
        "Model": rng.choice(["ICONIC", "EFIT", "ASTRO"], len(t)),
    })
    out.mkdir(parents=True, exist_ok=True)
    month = pd.to_datetime(t["start"]).dt.month
    with zipfile.ZipFile(out / "bikeshare-ridership-2024.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for m, g in df.groupby(month):
            buf = io.StringIO()
            g.to_csv(buf, index=False)
            z.writestr(f"bikeshare-ridership-2024/Bike share ridership 2024-{m:02d}.csv",
                       buf.getvalue().encode("cp1252"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(2024)
    w = a.out / "weather"
    w.mkdir(parents=True, exist_ok=True)
    for city, isd, ghcn in (("nyc", "725053-94728", "USW00094728"), ("toronto", "712650-99999", "CA006158355")):
        hourly, daily = synthetic_weather(rng)
        write_isd_lite(hourly, w / f"{isd}-2024.gz")
        write_ghcn(daily, ghcn, w / f"ghcn-{ghcn}.csv")
        trips = synthetic_trips(city, hourly, daily, rng)
        (write_nyc if city == "nyc" else write_toronto)(trips, a.out / city, rng)
        print(city, "synthetic trips", len(trips))


if __name__ == "__main__":
    main()
