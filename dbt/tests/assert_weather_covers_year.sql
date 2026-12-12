-- Both cities need a weather row for every day of the year.
select city, count(*) as n_days
from {{ ref('stg_weather_daily') }}
group by city
having count(*) <> datediff('day', date '{{ var("year") }}-01-01', date '{{ var("year") + 1 }}-01-01')
