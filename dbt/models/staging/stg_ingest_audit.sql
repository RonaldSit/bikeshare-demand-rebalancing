{{ config(materialized = "table") }}
-- Materialised so the analysis can read it from any working directory.
select
    city,
    year,
    files,
    rows_read,
    bad_timestamp,
    outside_year,
    missing_station,
    too_short,
    too_long,
    rows_kept
from {{ source('interim', 'audit') }}
