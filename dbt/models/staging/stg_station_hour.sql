select
    city,
    station_id,
    ts_hour,
    departures,
    arrivals
from {{ source('interim', 'station_hour') }}
where year(ts_hour) = {{ var('year') }}
