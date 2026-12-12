-- Every trip kept by ingestion appears exactly once as a departure in the warehouse.
select a.city, a.rows_kept, coalesce(f.departures, 0) as departures
from {{ ref('stg_ingest_audit') }} a
left join (select city, sum(departures) as departures from {{ ref('stg_station_hour') }} group by city) f
    using (city)
where a.rows_kept <> coalesce(f.departures, 0)
