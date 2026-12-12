{{ config(severity = 'warn') }}
-- Warn when ingestion drops more than 2% of raw rows: a schema change upstream would show here first.
select city, rows_read, rows_kept, 1 - rows_kept / rows_read as drop_rate
from {{ ref('stg_ingest_audit') }}
where 1 - rows_kept / rows_read > 0.02
