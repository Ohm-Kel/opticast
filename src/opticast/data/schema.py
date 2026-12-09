"""Column contract of the processed sales table (``data/processed/sales.parquet``)."""

from __future__ import annotations

SALES_COLUMNS: tuple[str, ...] = (
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "d_num",
    "date",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap",
    "sell_price",
    "sales",
)

KEY_COLUMNS: tuple[str, str] = ("item_id", "d_num")
