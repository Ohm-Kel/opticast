"""Leakage and correctness tests for the P-day (cumulative) feature and target builder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from helpers import reference_transform
from opticast.config import DataConfig
from opticast.features.cumulative import (
    PERIOD_FEATURES,
    build_period_features,
    period_training_rows,
    with_calendar_rows,
)

P = 10
NUMERIC = [f for f in PERIOD_FEATURES if f not in {"item_id", "dept_id"}]
CALENDAR = {"origin_wday", "target_month", "snap_days", "event_days"}
SALES_BASED = [f for f in NUMERIC if f not in CALENDAR]


@pytest.fixture
def sales(synthetic_dataset: DataConfig) -> pd.DataFrame:
    cfg = synthetic_dataset
    return reference_transform(cfg.paths.raw_dir, cfg.store_id, cfg.cat_id)


def _row(features: pd.DataFrame, item: str, d: int, cols: list[str]) -> pd.Series:
    row = features[(features["item_id"] == item) & (features["d_num"] == d)]
    return row[cols].iloc[0]


def _series(sales: pd.DataFrame, item: str) -> pd.Series:
    return sales[sales["item_id"] == item].set_index("d_num")["sales"]


def test_features_at_origin_ignore_sales_after_origin(sales: pd.DataFrame) -> None:
    item = sales["item_id"].iloc[0]
    origin = 80
    base = build_period_features(sales, P)
    perturbed = sales.copy()
    late = (perturbed["item_id"] == item) & (perturbed["d_num"] > origin)
    perturbed.loc[late, "sales"] = np.random.default_rng(0).integers(0, 1000, late.sum())
    moved = build_period_features(perturbed, P)
    pd.testing.assert_series_equal(
        _row(base, item, origin, NUMERIC), _row(moved, item, origin, NUMERIC)
    )
    assert _row(base, item, origin, ["y"])["y"] != _row(moved, item, origin, ["y"])["y"]


def test_sales_on_the_origin_day_are_used(sales: pd.DataFrame) -> None:
    item = sales["item_id"].iloc[0]
    perturbed = sales.copy()
    perturbed.loc[(perturbed["item_id"] == item) & (perturbed["d_num"] == 80), "sales"] = 999
    row = _row(build_period_features(perturbed, P), item, 80, SALES_BASED)
    assert row["sales_0"] == 999 and row["days_since_sale"] == 0


def test_target_is_the_next_p_days_and_features_are_exact(sales: pd.DataFrame) -> None:
    item = sales["item_id"].iloc[0]
    series = _series(sales, item)
    s = 70
    feats = build_period_features(sales, P)
    row = feats[(feats["item_id"] == item) & (feats["d_num"] == s)].iloc[0]
    assert row["y"] == series.loc[s + 1 : s + P].sum()
    assert row["sum_last_p"] == series.loc[s - P + 1 : s].sum()
    assert row["sum_7"] == series.loc[s - 6 : s].sum()
    assert row["mean_28"] == pytest.approx(series.loc[s - 27 : s].mean())
    assert row["sale_share_28"] == pytest.approx((series.loc[s - 27 : s] > 0).mean())


def test_target_is_nan_unless_all_p_days_are_observed(sales: pd.DataFrame) -> None:
    covariates = sales.drop(columns="sales")
    frame = with_calendar_rows(
        sales[sales["d_num"] <= 80], covariates, origin_d=80, protection_period=P
    )
    feats = build_period_features(frame, P)
    tail = feats[feats["d_num"] > 80 - P]
    assert tail["y"].isna().all()
    assert feats[feats["d_num"] == 80 - P]["y"].notna().all()


def test_training_rows_need_origin_plus_p_within_cutoff(sales: pd.DataFrame) -> None:
    feats = build_period_features(sales, P)
    rows = period_training_rows(feats, cutoff_d=100, protection_period=P)
    assert int(rows["d_num"].max()) + P == 100
    assert rows["y"].notna().all()
    later = period_training_rows(feats, cutoff_d=100, protection_period=P, first_origin_d=60)
    assert int(later["d_num"].min()) >= 60


def test_training_targets_never_read_days_after_the_cutoff(sales: pd.DataFrame) -> None:
    cutoff = 100
    feats_true = build_period_features(sales, P)
    masked = sales.copy()
    masked.loc[masked["d_num"] > cutoff, "sales"] = 10_000
    feats_masked = build_period_features(masked, P)
    a = period_training_rows(feats_true, cutoff_d=cutoff, protection_period=P)
    b = period_training_rows(feats_masked, cutoff_d=cutoff, protection_period=P)
    pd.testing.assert_frame_equal(
        a[[*NUMERIC, "y"]].reset_index(drop=True), b[[*NUMERIC, "y"]].reset_index(drop=True)
    )


def test_calendar_counts_cover_the_target_window(sales: pd.DataFrame) -> None:
    item = sales["item_id"].iloc[0]
    one = sales[sales["item_id"] == item].set_index("d_num")
    feats = build_period_features(sales, P)
    row = feats[(feats["item_id"] == item) & (feats["d_num"] == 60)].iloc[0]
    assert row["snap_days"] == one.loc[61:70, "snap"].sum()
    assert row["event_days"] == one.loc[61:70, "event_type_1"].notna().sum()


def test_prediction_features_identical_with_or_without_the_true_future(
    sales: pd.DataFrame,
) -> None:
    covariates = sales.drop(columns="sales")
    masked = build_period_features(
        with_calendar_rows(
            sales[sales["d_num"] <= 80], covariates, origin_d=80, protection_period=P
        ),
        P,
    )
    full = build_period_features(sales, P)
    a = masked[masked["d_num"] == 80].sort_values("item_id")
    b = full[full["d_num"] == 80].sort_values("item_id")
    pd.testing.assert_frame_equal(
        a[NUMERIC].reset_index(drop=True), b[NUMERIC].reset_index(drop=True)
    )


def test_rejects_a_non_positive_period(sales: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="protection_period"):
        build_period_features(sales, 0)
