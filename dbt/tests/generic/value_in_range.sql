{% test value_in_range(model, column_name, min_value, max_value) %}
-- In-house range test so the project needs no dbt packages (CI runs offline).
select * from {{ model }}
where {{ column_name }} < {{ min_value }} or {{ column_name }} > {{ max_value }}
{% endtest %}
