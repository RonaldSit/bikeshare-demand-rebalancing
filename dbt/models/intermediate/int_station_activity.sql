-- One row per station: how often it is used, and whether it is stable enough to model.
-- Stations that opened, closed or were renumbered during the year are kept in the
-- warehouse but not modelled, because a day-ahead plan needs a station that exists all year.
with daily as (
    select
        city,
        station_id,
        cast(ts_hour - interval ({{ var('day_start_hour') }}) hour as date) as op_date,
        sum(departures + arrivals) as trip_ends
    from {{ ref('stg_station_hour') }}
    group by all
),
city_days as (
    select city, count(distinct op_date) as city_days
    from daily
    where year(op_date) = {{ var('year') }}
    group by city
),
per_station as (
    select
        city,
        station_id,
        count(*) filter (where year(op_date) = {{ var('year') }}) as active_days,
        min(op_date)                                               as first_active_date,
        max(op_date)                                               as last_active_date,
        sum(trip_ends)                                             as trip_ends
    from daily
    group by all
)
select
    s.city,
    s.station_id,
    s.active_days,
    c.city_days,
    s.first_active_date,
    s.last_active_date,
    s.trip_ends,
    s.trip_ends / c.city_days                                    as trip_ends_per_day,
    (s.active_days >= {{ var('min_active_share') }} * c.city_days
        and s.trip_ends / c.city_days >= {{ var('min_trip_ends_per_day') }}) as is_modelled
from per_station s
join city_days c using (city)
