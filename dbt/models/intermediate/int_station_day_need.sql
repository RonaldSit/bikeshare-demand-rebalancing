-- The overnight rebalancing target for each station and operating day.
--
-- Walking through the day hour by hour, the running total of (departures - arrivals)
-- is how many bikes the station has lost since 04:00. Its peak is the smallest number
-- of bikes the station must hold at 04:00 to serve every observed departure without a
-- truck visit (bikes_needed). The deepest trough is how many empty docks it must hold
-- to accept every observed return (docks_needed).
with running as (
    select
        city,
        station_id,
        op_date,
        ts_hour,
        departures,
        arrivals,
        sum(departures - arrivals) over (
            partition by city, station_id, op_date
            order by ts_hour
            rows between unbounded preceding and current row
        ) as cum_net_out
    from {{ ref('int_station_hour_grid') }}
    where year(op_date) = {{ var('year') }}
)
select
    city,
    station_id,
    op_date,
    sum(departures)                         as departures,
    sum(arrivals)                           as arrivals,
    sum(departures) - sum(arrivals)         as net_out,
    greatest(0, max(cum_net_out))           as bikes_needed,
    greatest(0, -min(cum_net_out))          as docks_needed,
    count(*)                                as hours_in_day
from running
group by all
