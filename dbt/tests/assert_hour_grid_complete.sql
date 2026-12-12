-- Each modelled station has one row for every hour of the year (8,784 in 2024).
select city, station_id, count(*) as n_hours
from {{ ref('int_station_hour_grid') }}
group by all
having count(*) <> datediff('hour', timestamp '{{ var("year") }}-01-01', timestamp '{{ var("year") + 1 }}-01-01')
