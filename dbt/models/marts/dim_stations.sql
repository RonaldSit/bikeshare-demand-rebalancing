select
    a.city,
    a.station_id,
    s.station_name,
    s.lat,
    s.lng,
    a.first_active_date,
    a.last_active_date,
    a.active_days,
    a.trip_ends,
    round(a.trip_ends_per_day, 2) as trip_ends_per_day,
    a.is_modelled,
    case
        when not a.is_modelled then 'not modelled'
        when ntile(4) over (partition by a.city, a.is_modelled order by a.trip_ends_per_day) = 4 then 'busiest quarter'
        when ntile(4) over (partition by a.city, a.is_modelled order by a.trip_ends_per_day) = 1 then 'quietest quarter'
        else 'middle half'
    end as activity_tier
from {{ ref('int_station_activity') }} a
left join {{ ref('stg_stations') }} s using (city, station_id)
