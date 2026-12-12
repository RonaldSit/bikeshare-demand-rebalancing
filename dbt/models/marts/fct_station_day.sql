-- Station x operating day: the rebalancing targets plus calendar and that day's weather.
select
    n.city,
    n.station_id,
    n.op_date,
    n.departures,
    n.arrivals,
    n.net_out,
    n.bikes_needed,
    n.docks_needed,
    isodow(n.op_date)                     as day_of_week,
    isodow(n.op_date) >= 6                as is_weekend,
    h.holiday_date is not null            as is_holiday,
    month(n.op_date)                      as month,
    d.precip_mm,
    d.snow_mm,
    d.temp_mean_c,
    d.temp_max_c,
    d.wind_mean_ms
from {{ ref('int_station_day_need') }} n
left join {{ ref('holidays') }} h on h.city = n.city and h.holiday_date = n.op_date
left join {{ ref('stg_weather_daily') }} d on d.city = n.city and d.weather_date = n.op_date
