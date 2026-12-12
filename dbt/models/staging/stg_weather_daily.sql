select
    city,
    cast(date as date)       as weather_date,
    precip_mm,
    snow_mm,
    precip_missing,
    round(temp_mean_c, 2)    as temp_mean_c,
    round(temp_max_c, 2)     as temp_max_c,
    round(wind_mean_ms, 2)   as wind_mean_ms
from {{ source('interim', 'weather_daily') }}
