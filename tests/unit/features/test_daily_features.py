"""Leakage and correctness tests for the daily feature builder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from helpers import reference_transform
from opticast.config import DataConfig
from opticast.features.daily import (
    FEATURES,
    build_daily_features,
    training_rows,
    with_future_rows,
)

NUMERIC = [f for f in FEATURES if f not in {"item_id", "dept_id", "event"}]


@pytest.fixture
def sales(synthetic_dataset: DataConfig) -> pd.DataFrame:
    cfg = synthetic_dataset
    return reference_transform(cfg.paths.raw_dir, cfg.store_id, cfg.cat_id)


def _row(features: pd.DataFrame, item: str, d: int) -> pd.Series:
    row = features[(features["item_id"] == item) & (features["d_num"] == d)]
    return row[NUMERIC].iloc[0]


def test_features_of_day_d_ignore_sales_after_d_minus_28(sales: pd.DataFrame) -> None:
    item = sales["item_id"].iloc[0]
    target = int(sales[sales["item_id"] == item]["d_num"].max())
    base = build_daily_features(sales)
    perturbed = sales.copy()
    rng = np.random.default_rng(0)
    late = (perturbed["item_id"] == item) & (perturbed["d_num"] > target - 28)
    perturbed.loc[late, "sales"] = rng.integers(0, 1000, late.sum())
    moved = build_daily_features(perturbed)
    pd.testing.assert_series_equal(_row(base, item, target), _row(moved, item, target))


def test_sales_on_day_d_minus_28_do_change_the_features(sales: pd.DataFrame) -> None:
    item = sales["item_id"].iloc[0]
    target = int(sales[sales["item_id"] == item]["d_num"].max())
    perturbed = sales.copy()
    perturbed.loc[(perturbed["item_id"] == item) & (perturbed["d_num"] == target - 28), "sales"] = (
        999
    )
    before = _row(build_daily_features(sales), item, target)
    after = _row(build_daily_features(perturbed), item, target)
    assert after["lag_28"] == 999 and before["lag_28"] != 999


def test_lags_are_exact(sales: pd.DataFrame) -> None:
    feats = build_daily_features(sales)
    item = sales["item_id"].iloc[0]
    series = sales[sales["item_id"] == item].set_index("d_num")["sales"]
    d = int(series.index.max())
    row = _row(feats, item, d)
    assert row["lag_28"] == series[d - 28] and row["lag_56"] == series[d - 56]
    assert row["mean_7"] == pytest.approx(series.loc[d - 34 : d - 28].mean())
    assert row["sale_share_28"] == pytest.approx((series.loc[d - 55 : d - 28] > 0).mean())


def test_training_rows_never_pass_the_cutoff(sales: pd.DataFrame) -> None:
    feats = build_daily_features(sales)
    rows = training_rows(feats, cutoff_d=90)
    assert rows["d_num"].max() == 90 and rows["sales"].notna().all()


def test_future_rows_carry_no_sales(sales: pd.DataFrame) -> None:
    covariates = sales.drop(columns="sales")
    history = sales[sales["d_num"] <= 90]
    frame = with_future_rows(history, covariates, origin_d=90, horizon=28)
    future = frame[frame["d_num"] > 90]
    assert future["sales"].isna().all() and future["d_num"].max() == 118


def test_forecast_features_identical_with_or_without_true_future(sales: pd.DataFrame) -> None:
    covariates = sales.drop(columns="sales")
    masked = build_daily_features(
        with_future_rows(sales[sales["d_num"] <= 90], covariates, origin_d=90, horizon=28)
    )
    full = build_daily_features(sales)
    a = masked[masked["d_num"].between(91, 118)].sort_values(["item_id", "d_num"])
    b = full[full["d_num"].between(91, 118)].sort_values(["item_id", "d_num"])
    pd.testing.assert_frame_equal(
        a[NUMERIC].reset_index(drop=True), b[NUMERIC].reset_index(drop=True)
    )


def test_categories_fixed_across_frames(sales: pd.DataFrame) -> None:
    items = sorted(sales["item_id"].unique())
    depts = sorted(sales["dept_id"].unique())
    part = sales[sales["item_id"] == items[-1]]
    feats = build_daily_features(part, items=items, depts=depts)
    assert list(feats["item_id"].cat.categories) == items
