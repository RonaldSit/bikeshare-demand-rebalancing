"""Raw trip files -> tidy station-hour flows (parquet).

Raw trip files are large (Citi Bike 2024 is ~44M trips), so they are never loaded into
the warehouse as-is. This step reads each monthly file once with DuckDB, normalises the
two cities' different schemas to one trip schema, applies the trip filters, and keeps
only what the analysis needs:

* ``station_hour.parquet``: departures and arrivals per station per local clock hour
* ``stations.parquet``: one row per station id (most frequent name, median coordinates)
* ``audit.json``: rows read and rows dropped by each filter, so the warehouse tests can
  reconcile totals.

Usage::

    python -m bikeshare.ingest --city nyc --raw data/raw/nyc --out data/interim/nyc
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import duckdb

MIN_TRIP_SECONDS = 60          # Citi Bike's own convention: shorter trips are false starts
MAX_TRIP_SECONDS = 24 * 3600   # longer trips are lost/stolen bikes or system errors


def normalise_column(name: str) -> str:
    """'Trip  Duration ' -> 'trip_duration'; strips BOMs and odd characters."""
    name = name.replace("﻿", "").strip().lower()
    name = re.sub(r"[^0-9a-z]+", "_", name)
    return name.strip("_")


# Logical field -> accepted normalised source column names (first match wins).
COLUMN_ALIASES = {
    "trip_id": ["ride_id", "trip_id"],
    "started_at": ["started_at", "start_time", "starttime"],
    "ended_at": ["ended_at", "end_time", "stoptime"],
    "start_station_id": ["start_station_id"],
    "end_station_id": ["end_station_id"],
    "start_station_name": ["start_station_name"],
    "end_station_name": ["end_station_name"],
    "start_lat": ["start_lat", "start_station_latitude"],
    "start_lng": ["start_lng", "start_station_longitude"],
    "end_lat": ["end_lat", "end_station_latitude"],
    "end_lng": ["end_lng", "end_station_longitude"],
    "user_type": ["member_casual", "user_type", "usertype"],
    "duration_s": ["trip_duration", "tripduration", "trip_duration_seconds"],
}

# Timestamp formats seen in the two publishers' files.
TIMESTAMP_FORMATS = [
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%Y-%m-%d %H:%M",
]


def resolve_columns(columns: list[str]) -> dict[str, str | None]:
    """Map logical fields to the actual column names present in one file."""
    norm = {normalise_column(c): c for c in columns}
    out: dict[str, str | None] = {}
    for field, aliases in COLUMN_ALIASES.items():
        out[field] = next((norm[a] for a in aliases if a in norm), None)
    missing = [f for f in ("started_at", "ended_at", "start_station_id", "end_station_id") if out[f] is None]
    if missing:
        raise ValueError(f"required columns not found: {missing}; got {columns}")
    return out


def parse_ts_sql(col: str) -> str:
    """SQL expression parsing a varchar timestamp in any known format."""
    tries = ", ".join(f"try_strptime({col}, '{f}')" for f in TIMESTAMP_FORMATS)
    return f"coalesce({tries})"


def extract_csvs(raw_dir: Path, work: Path) -> list[Path]:
    """Return every CSV under raw_dir, unpacking zip files (and zips inside zips) into work."""
    found: list[Path] = sorted(p for p in raw_dir.rglob("*.csv"))
    stack = sorted(raw_dir.rglob("*.zip"))
    n = 0
    while stack:
        zf = stack.pop(0)
        dest = work / f"z{n}"
        n += 1
        with zipfile.ZipFile(zf) as z:
            for member in z.namelist():
                base = Path(member).name
                if base.startswith(".") or "__MACOSX" in member:
                    continue
                if member.lower().endswith((".csv", ".zip")):
                    target = dest / base
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(member) as src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out)
                    if base.lower().endswith(".zip"):
                        stack.append(target)
                    else:
                        found.append(target)
    return found


def read_header(path: Path) -> list[str]:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=enc) as fh:
                line = fh.readline()
            return [c.strip().strip('"') for c in line.rstrip("\r\n").split(",")]
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode header of {path}")


def trips_select_sql(path: Path) -> str:
    """One SELECT that turns a raw file into the common trip schema (all varchar in)."""
    cols = resolve_columns(read_header(path))
    q = lambda c: f'"{c}"' if c else "NULL"  # noqa: E731
    p = str(path).replace("'", "''")
    return f"""
        SELECT
            {parse_ts_sql(q(cols['started_at']))}                  AS started_at,
            {parse_ts_sql(q(cols['ended_at']))}                    AS ended_at,
            nullif(trim({q(cols['start_station_id'])}), '')        AS start_station_id,
            nullif(trim({q(cols['end_station_id'])}), '')          AS end_station_id,
            nullif(trim({q(cols['start_station_name'])}), '')      AS start_station_name,
            nullif(trim({q(cols['end_station_name'])}), '')        AS end_station_name,
            try_cast({q(cols['start_lat'])} AS DOUBLE)              AS start_lat,
            try_cast({q(cols['start_lng'])} AS DOUBLE)              AS start_lng,
            try_cast({q(cols['end_lat'])} AS DOUBLE)                AS end_lat,
            try_cast({q(cols['end_lng'])} AS DOUBLE)                AS end_lng,
            try_cast({q(cols['duration_s'])} AS DOUBLE)             AS duration_s
        FROM read_csv('{p}', all_varchar = true, header = true, ignore_errors = true,
                      encoding = '{ 'utf-8' if _is_utf8(path) else 'latin-1' }')
    """


def _is_utf8(path: Path) -> bool:
    try:
        with open(path, encoding="utf-8") as fh:
            for _ in range(2000):
                if not fh.readline():
                    break
        return True
    except UnicodeDecodeError:
        return False


def strip_decimal_suffix(station_id: str | None) -> str | None:
    """Toronto ids sometimes arrive as '7000.0'; Citi Bike ids like '6019.04' are real ids."""
    if station_id is None:
        return None
    return station_id[:-2] if station_id.endswith(".0") and station_id[:-2].isdigit() else station_id


def ingest(city: str, raw_dir: Path, out_dir: Path, year: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = false")
    con.execute("SET memory_limit = '10GB'")
    con.execute(f"SET temp_directory = '{out_dir.parent / '.duckdb_tmp'}'")
    con.create_function("strip_decimal_suffix", strip_decimal_suffix, ["VARCHAR"], "VARCHAR")
    with tempfile.TemporaryDirectory() as tmp:
        files = extract_csvs(raw_dir, Path(tmp))
        if not files:
            raise SystemExit(f"no CSV or zip files under {raw_dir}")
        union = "\nUNION ALL\n".join(trips_select_sql(f) for f in files)
        con.execute(f"CREATE TEMP TABLE trips_raw AS {union}")
    # Toronto timestamps have minute precision, so its own duration column (seconds) is used
    # when present; Citi Bike has none and its millisecond timestamps give the duration.
    con.execute("""
        UPDATE trips_raw SET start_station_id = strip_decimal_suffix(start_station_id),
                             end_station_id   = strip_decimal_suffix(end_station_id),
                             duration_s = coalesce(duration_s, date_diff('millisecond', started_at, ended_at) / 1000.0)
    """)
    audit = con.execute(f"""
        SELECT
          count(*)                                                        AS rows_read,
          count(*) FILTER (WHERE started_at IS NULL OR ended_at IS NULL)   AS bad_timestamp,
          count(*) FILTER (WHERE year(started_at) <> {year})               AS outside_year,
          count(*) FILTER (WHERE start_station_id IS NULL OR end_station_id IS NULL) AS missing_station,
          count(*) FILTER (WHERE duration_s < {MIN_TRIP_SECONDS}) AS too_short,
          count(*) FILTER (WHERE duration_s > {MAX_TRIP_SECONDS}) AS too_long
        FROM trips_raw
    """).df().iloc[0].to_dict()
    con.execute(f"""
        CREATE TEMP TABLE trips AS
        SELECT * FROM trips_raw
        WHERE started_at IS NOT NULL AND ended_at IS NOT NULL
          AND year(started_at) = {year}
          AND start_station_id IS NOT NULL AND end_station_id IS NOT NULL
          AND duration_s BETWEEN {MIN_TRIP_SECONDS} AND {MAX_TRIP_SECONDS}
    """)
    audit["rows_kept"] = con.execute("SELECT count(*) FROM trips").fetchone()[0]
    audit = {k: int(v) for k, v in audit.items()}
    audit["city"] = city
    audit["year"] = year
    audit["files"] = len(files)

    con.execute(f"""
        COPY (
          WITH dep AS (
            SELECT start_station_id AS station_id, date_trunc('hour', started_at) AS ts_hour, count(*) AS departures
            FROM trips GROUP BY ALL),
          arr AS (
            SELECT end_station_id AS station_id, date_trunc('hour', ended_at) AS ts_hour, count(*) AS arrivals
            FROM trips WHERE year(ended_at) = {year} GROUP BY ALL)
          SELECT '{city}' AS city, coalesce(d.station_id, a.station_id) AS station_id,
                 coalesce(d.ts_hour, a.ts_hour) AS ts_hour,
                 coalesce(departures, 0)::INTEGER AS departures, coalesce(arrivals, 0)::INTEGER AS arrivals
          FROM dep d FULL OUTER JOIN arr a USING (station_id, ts_hour)
          ORDER BY station_id, ts_hour
        ) TO '{out_dir / "station_hour.parquet"}' (FORMAT parquet)
    """)
    con.execute(f"""
        COPY (
          WITH ends AS (
            SELECT start_station_id AS station_id, start_station_name AS name, start_lat AS lat, start_lng AS lng FROM trips
            UNION ALL
            SELECT end_station_id, end_station_name, end_lat, end_lng FROM trips)
          SELECT '{city}' AS city, station_id,
                 mode(name) AS station_name,
                 median(lat) FILTER (WHERE lat BETWEEN -90 AND 90 AND lat <> 0) AS lat,
                 median(lng) FILTER (WHERE lng BETWEEN -180 AND 180 AND lng <> 0) AS lng,
                 count(*) AS trip_ends
          FROM ends GROUP BY station_id ORDER BY station_id
        ) TO '{out_dir / "stations.parquet"}' (FORMAT parquet)
    """)
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2))
    return audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--year", type=int, default=2024)
    a = ap.parse_args()
    print(json.dumps(ingest(a.city, a.raw, a.out, a.year), indent=2))


if __name__ == "__main__":
    main()
