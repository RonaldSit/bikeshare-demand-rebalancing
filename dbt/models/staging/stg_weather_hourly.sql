select
    city,
    ts_hour,
    round(temp_c, 2)  as temp_c,
    round(wind_ms, 2) as wind_ms,
    imputed           as weather_imputed
from {{ source('interim', 'weather_hourly') }}
