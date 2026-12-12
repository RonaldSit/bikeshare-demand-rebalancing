select
    city,
    station_id,
    station_name,
    lat,
    lng,
    trip_ends
from {{ source('interim', 'stations') }}
