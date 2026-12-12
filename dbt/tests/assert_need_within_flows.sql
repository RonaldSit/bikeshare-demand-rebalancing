-- The overnight targets can never exceed the day's departures (bikes) or arrivals (docks),
-- and net outflow must sit between -docks_needed and bikes_needed.
select *
from {{ ref('int_station_day_need') }}
where bikes_needed > departures
   or docks_needed > arrivals
   or net_out > bikes_needed
   or -net_out > docks_needed
