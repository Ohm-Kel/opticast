from __future__ import annotations

from pathlib import Path

import pandas as pd

from opticast.data.synthetic import (
    SyntheticSpec,
    make_calendar,
    make_sales_and_prices,
    write_raw_files,
)


def test_same_seed_same_data(spec: SyntheticSpec) -> None:
    calendar = make_calendar(spec.n_days)
    first, _ = make_sales_and_prices(spec, calendar)
    second, _ = make_sales_and_prices(spec, calendar)
    pd.testing.assert_frame_equal(first, second)


def test_different_seed_different_data(spec: SyntheticSpec) -> None:
    calendar = make_calendar(spec.n_days)
    first, _ = make_sales_and_prices(spec, calendar)
    other = SyntheticSpec(
        n_days=spec.n_days, items_per_dept=spec.items_per_dept, seed=spec.seed + 1
    )
    second, _ = make_sales_and_prices(other, calendar)
    assert not first.equals(second)


def test_raw_layout_matches_m5(spec: SyntheticSpec, tmp_path: Path) -> None:
    paths = write_raw_files(spec, tmp_path)
    sales = pd.read_csv(paths["sales"])
    calendar = pd.read_csv(paths["calendar"])
    prices = pd.read_csv(paths["prices"])
    assert list(sales.columns[:6]) == ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    assert sales.columns[-1] == f"d_{spec.n_days}"
    assert len(calendar) == spec.n_days + 28  # like M5, calendar runs past the sales
    assert {"snap_CA", "wm_yr_wk", "event_name_1"} <= set(calendar.columns)
    assert list(prices.columns) == ["store_id", "item_id", "wm_yr_wk", "sell_price"]


def test_contains_out_of_scope_rows(spec: SyntheticSpec, tmp_path: Path) -> None:
    sales = pd.read_csv(write_raw_files(spec, tmp_path)["sales"])
    in_scope = sales[(sales["store_id"] == spec.store_id) & (sales["cat_id"] == spec.cat_id)]
    assert len(in_scope) == spec.scope_items
    assert len(sales) > len(in_scope)  # other store and other category exist to test filters


def test_every_item_has_a_first_sale(spec: SyntheticSpec) -> None:
    sales, _ = make_sales_and_prices(spec, make_calendar(spec.n_days))
    day_columns = [c for c in sales.columns if c.startswith("d_")]
    assert (sales[day_columns].sum(axis=1) > 0).all()
    assert (sales[day_columns].to_numpy() >= 0).all()
