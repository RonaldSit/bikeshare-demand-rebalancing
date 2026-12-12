-- Complete hour grid for modelled stations: an hour with no trips is a real zero,
-- not a missing row. Forecasts and the cumulative net-flow need both depend on that.
with hours as (
    select unnest(generate_series(
        timestamp '{{ var("year") }}-01-01 00:00:00',
        timestamp '{{ var("year") }}-12-31 23:00:00',
        interval 1 hour)) as ts_hour
),
stations as (
    select city, station_id from {{ ref('int_station_activity') }} where is_modelled
)
select
    s.city,
    s.station_id,
    h.ts_hour,
    cast(h.ts_hour - interval ({{ var('day_start_hour') }}) hour as date) as op_date,
    coalesce(f.departures, 0) as departures,
    coalesce(f.arrivals, 0)   as arrivals
from stations s
cross join hours h
left join {{ ref('stg_station_hour') }} f
    on f.city = s.city and f.station_id = s.station_id and f.ts_hour = h.ts_hour
