-- Station-hour fact for forecasting: flows, calendar and weather.
select
    g.city,
    g.station_id,
    g.ts_hour,
    g.op_date,
    g.departures,
    g.arrivals,
    hour(g.ts_hour)                                  as hour_of_day,
    isodow(g.ts_hour)                                as day_of_week,
    isodow(g.ts_hour) >= 6                           as is_weekend,
    h.holiday_date is not null                       as is_holiday,
    w.temp_c,
    w.wind_ms,
    d.precip_mm                                      as day_precip_mm,
    d.snow_mm                                        as day_snow_mm
from {{ ref('int_station_hour_grid') }} g
left join {{ ref('holidays') }} h
    on h.city = g.city and h.holiday_date = cast(g.ts_hour as date)
left join {{ ref('stg_weather_hourly') }} w
    on w.city = g.city and w.ts_hour = g.ts_hour
left join {{ ref('stg_weather_daily') }} d
    on d.city = g.city and d.weather_date = cast(g.ts_hour as date)
