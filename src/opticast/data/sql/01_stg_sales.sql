-- Stage 1: keep only the study scope, then turn the wide d_1..d_N columns into rows.
-- Filtering before UNPIVOT means we unpivot about 1,437 rows instead of 30,490.
-- Double-brace placeholders are rendered by opticast.data.ingest with safely quoted literals.

CREATE OR REPLACE TEMP TABLE wide_scope AS
SELECT *
FROM read_csv({{sales_csv}}, header = true)
WHERE store_id = {{store_id}}
  AND cat_id = {{cat_id}};

CREATE OR REPLACE TABLE stg_sales AS
WITH long AS (
    UNPIVOT wide_scope
    ON COLUMNS(* EXCLUDE (id, item_id, dept_id, cat_id, store_id, state_id))
    INTO NAME d VALUE sales
)
SELECT
    item_id,
    dept_id,
    cat_id,
    store_id,
    CAST(substr(d, 3) AS INTEGER) AS d_num,
    CAST(sales AS INTEGER) AS sales
FROM long;
