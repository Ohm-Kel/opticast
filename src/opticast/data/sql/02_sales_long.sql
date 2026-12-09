-- Stage 2: attach calendar and weekly prices, then drop each item's pre-launch days.
-- An item's series starts at its first non-zero sale: zeros before launch are not demand
-- and would distort intermittency measures, scaling and zero-rate based stockout flags.

CREATE OR REPLACE TEMP TABLE stg_calendar AS
SELECT
    CAST(substr(d, 3) AS INTEGER) AS d_num,
    CAST(date AS DATE)            AS date,
    CAST(wm_yr_wk AS INTEGER)     AS wm_yr_wk,
    CAST(weekday AS VARCHAR)      AS weekday,
    CAST(wday AS INTEGER)         AS wday,
    CAST(month AS INTEGER)        AS month,
    CAST(year AS INTEGER)         AS year,
    CAST(event_name_1 AS VARCHAR) AS event_name_1,
    CAST(event_type_1 AS VARCHAR) AS event_type_1,
    CAST(event_name_2 AS VARCHAR) AS event_name_2,
    CAST(event_type_2 AS VARCHAR) AS event_type_2,
    CAST({{snap_column}} AS INTEGER) AS snap
FROM read_csv({{calendar_csv}}, header = true);

CREATE OR REPLACE TEMP TABLE stg_prices AS
SELECT
    CAST(item_id AS VARCHAR)    AS item_id,
    CAST(wm_yr_wk AS INTEGER)   AS wm_yr_wk,
    CAST(sell_price AS DOUBLE)  AS sell_price
FROM read_csv({{prices_csv}}, header = true)
WHERE store_id = {{store_id}};

CREATE OR REPLACE TABLE sales_long AS
WITH joined AS (
    SELECT
        s.item_id,
        s.dept_id,
        s.cat_id,
        s.store_id,
        s.d_num,
        c.date,
        c.wm_yr_wk,
        c.weekday,
        c.wday,
        c.month,
        c.year,
        c.event_name_1,
        c.event_type_1,
        c.event_name_2,
        c.event_type_2,
        c.snap,
        p.sell_price,
        s.sales
    FROM stg_sales AS s
    INNER JOIN stg_calendar AS c ON c.d_num = s.d_num
    LEFT JOIN stg_prices AS p ON p.item_id = s.item_id AND p.wm_yr_wk = c.wm_yr_wk
),
first_sale AS (
    SELECT item_id, min(d_num) AS first_sale_d
    FROM stg_sales
    WHERE sales > 0
    GROUP BY item_id
)
SELECT j.*
FROM joined AS j
INNER JOIN first_sale AS f ON f.item_id = j.item_id
WHERE j.d_num >= f.first_sale_d
ORDER BY j.item_id, j.d_num;
