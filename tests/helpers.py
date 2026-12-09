"""Test helpers, including an independent pandas re-implementation of the SQL pipeline.

The SQL integration test compares DuckDB's output with ``reference_transform``. Two
implementations written separately that agree exactly are much stronger evidence than
one implementation checked against hand-picked numbers (differential testing).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from opticast.data.schema import SALES_COLUMNS


def reference_transform(raw_dir: Path, store_id: str, cat_id: str) -> pd.DataFrame:
    """Pandas version of 01_stg_sales.sql + 02_sales_long.sql."""
    wide = pd.read_csv(raw_dir / "sales_train_evaluation.csv")
    wide = wide[(wide["store_id"] == store_id) & (wide["cat_id"] == cat_id)]
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    long = wide.melt(id_vars=id_cols, var_name="d", value_name="sales")
    long["d_num"] = long["d"].str[2:].astype(int)

    calendar = pd.read_csv(raw_dir / "calendar.csv")
    calendar["d_num"] = calendar["d"].str[2:].astype(int)
    state = store_id.split("_", maxsplit=1)[0]
    calendar = calendar.rename(columns={f"snap_{state}": "snap"})
    calendar["date"] = pd.to_datetime(calendar["date"]).dt.date

    prices = pd.read_csv(raw_dir / "sell_prices.csv")
    prices = prices[prices["store_id"] == store_id][["item_id", "wm_yr_wk", "sell_price"]]

    joined = long.merge(calendar, on="d_num", how="inner").merge(
        prices, on=["item_id", "wm_yr_wk"], how="left"
    )
    first_sale = joined[joined["sales"] > 0].groupby("item_id")["d_num"].min()
    joined = joined[joined["item_id"].isin(first_sale.index)]
    joined = joined[joined["d_num"] >= joined["item_id"].map(first_sale)]
    return joined[list(SALES_COLUMNS)].sort_values(["item_id", "d_num"]).reset_index(drop=True)
