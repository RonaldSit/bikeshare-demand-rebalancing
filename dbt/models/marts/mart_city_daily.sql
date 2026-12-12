-- City x calendar day: all trips (every station, modelled or not) with weather.
with trips as (
    select city, cast(ts_hour as date) as trip_date, sum(departures) as trips
    from {{ ref('stg_station_hour') }}
    group by all
),
need as (
    select city, op_date as trip_date,
           sum(bikes_needed) as bikes_needed, sum(docks_needed) as docks_needed,
           sum(abs(net_out)) as abs_net_out
    from {{ ref('fct_station_day') }}
    group by all
)
select
    t.city,
    t.trip_date,
    t.trips,
    n.bikes_needed,
    n.docks_needed,
    n.abs_net_out,
    isodow(t.trip_date)                 as day_of_week,
    isodow(t.trip_date) >= 6            as is_weekend,
    h.holiday_date is not null          as is_holiday,
    d.precip_mm,
    d.snow_mm,
    d.temp_mean_c,
    d.temp_max_c,
    d.wind_mean_ms
from trips t
left join need n using (city, trip_date)
left join {{ ref('holidays') }} h on h.city = t.city and h.holiday_date = t.trip_date
left join {{ ref('stg_weather_daily') }} d on d.city = t.city and d.weather_date = t.trip_date
