import json
import zipfile

import duckdb
import pytest

from bikeshare.ingest import ingest, normalise_column, resolve_columns, strip_decimal_suffix

CITIBIKE_HEADER = ("ride_id,rideable_type,started_at,ended_at,start_station_name,start_station_id,"
                   "end_station_name,end_station_id,start_lat,start_lng,end_lat,end_lng,member_casual")
TORONTO_HEADER = ("Trip Id,Trip  Duration,Start Station Id,Start Time,Start Station Name,End Station Id,"
                  "End Time,End Station Name,Bike Id,User Type,Model")


def test_normalise_column_handles_bom_spaces_and_case():
    assert normalise_column("﻿Trip  Duration ") == "trip_duration"
    assert normalise_column("Start Station Id") == "start_station_id"


def test_resolve_columns_for_both_publishers():
    nyc = resolve_columns(CITIBIKE_HEADER.split(","))
    tor = resolve_columns(TORONTO_HEADER.split(","))
    assert nyc["started_at"] == "started_at" and nyc["duration_s"] is None
    assert tor["started_at"] == "Start Time" and tor["duration_s"] == "Trip  Duration"
    assert tor["start_lat"] is None


def test_resolve_columns_rejects_unknown_layout():
    with pytest.raises(ValueError):
        resolve_columns(["a", "b", "c"])


@pytest.mark.parametrize("raw,expected", [("7000.0", "7000"), ("6019.04", "6019.04"), ("7076", "7076"), (None, None)])
def test_strip_decimal_suffix(raw, expected):
    assert strip_decimal_suffix(raw) == expected


def test_ingest_citibike_filters_and_flows(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = [
        "a,classic_bike,2024-03-01 08:10:00.000,2024-03-01 08:25:00.000,A,1.01,B,2.02,40.7,-74.0,40.8,-74.0,member",
        "b,classic_bike,2024-03-01 08:50:00.000,2024-03-01 09:05:00.000,A,1.01,B,2.02,40.7,-74.0,40.8,-74.0,member",
        "c,classic_bike,2024-03-01 08:15:00.000,2024-03-01 08:15:30.000,A,1.01,A,1.01,40.7,-74.0,40.7,-74.0,member",  # 30 s
        "d,electric_bike,2024-03-01 08:20:00.000,2024-03-01 08:40:00.000,B,2.02,,,40.8,-74.0,40.9,-74.0,casual",   # no end
        "e,classic_bike,2023-12-31 23:50:00.000,2024-01-01 00:10:00.000,A,1.01,B,2.02,40.7,-74.0,40.8,-74.0,member",  # last year
    ]
    (raw / "202403-citibike-tripdata.csv").write_text(CITIBIKE_HEADER + "\n" + "\n".join(rows) + "\n")
    audit = ingest("nyc", raw, tmp_path / "out", 2024)
    assert audit["rows_read"] == 5
    assert audit["too_short"] == 1 and audit["missing_station"] == 1 and audit["outside_year"] == 1
    assert audit["rows_kept"] == 2
    flows = duckdb.sql(f"select * from '{tmp_path / 'out' / 'station_hour.parquet'}' order by station_id, ts_hour").df()
    a = flows[flows.station_id == "1.01"]
    assert a["departures"].sum() == 2 and a["ts_hour"].dt.hour.tolist() == [8]
    b = flows[flows.station_id == "2.02"].set_index(flows[flows.station_id == "2.02"]["ts_hour"].dt.hour)
    assert b.loc[8, "arrivals"] == 1 and b.loc[9, "arrivals"] == 1
    assert json.loads((tmp_path / "out" / "audit.json").read_text())["rows_kept"] == 2


def test_ingest_toronto_zip_us_dates_and_duration_column(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    body = "\n".join([
        "1,600,7076,07/15/2024 17:05,York St,7033,07/15/2024 17:15,Union Station,11,Annual Member,ICONIC",
        "2,45,7076,07/15/2024 17:06,York St,7076,07/15/2024 17:07,York St,12,Annual Member,ICONIC",   # 45 s
        "3,900,7033.0,07/15/2024 18:00,Union Station,7076,07/15/2024 18:15,York St,13,Casual Member,EFIT",
    ])
    with zipfile.ZipFile(raw / "bikeshare-ridership-2024.zip", "w") as z:
        z.writestr("bikeshare-ridership-2024/Bike share ridership 2024-07.csv",
                   (TORONTO_HEADER + "\n" + body + "\n").encode("cp1252"))
    audit = ingest("toronto", raw, tmp_path / "out", 2024)
    assert audit["rows_kept"] == 2 and audit["too_short"] == 1
    st = duckdb.sql(f"select station_id from '{tmp_path / 'out' / 'stations.parquet'}' order by 1").df()
    assert st["station_id"].tolist() == ["7033", "7076"]   # '7033.0' normalised
