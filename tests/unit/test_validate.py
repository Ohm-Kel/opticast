from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from helpers import reference_transform
from opticast.config import DataConfig
from opticast.data.validate import DataValidationError, validate_sales


@pytest.fixture
def clean(synthetic_dataset: DataConfig) -> pd.DataFrame:
    cfg = synthetic_dataset
    return reference_transform(cfg.paths.raw_dir, cfg.store_id, cfg.cat_id)


def _validate(df: pd.DataFrame, cfg: DataConfig) -> list[str]:
    report = validate_sales(
        df,
        store_id=cfg.store_id,
        cat_id=cfg.cat_id,
        first_date=cfg.first_date,
        last_date=cfg.last_date,
    )
    return [check.name for check in report.failures()]


def test_clean_data_passes(clean: pd.DataFrame, synthetic_dataset: DataConfig) -> None:
    assert _validate(clean, synthetic_dataset) == []


def test_duplicate_row_fails(clean: pd.DataFrame, synthetic_dataset: DataConfig) -> None:
    broken = pd.concat([clean, clean.iloc[[5]]], ignore_index=True)
    assert "unique_item_day" in _validate(broken, synthetic_dataset)


def test_gap_fails(clean: pd.DataFrame, synthetic_dataset: DataConfig) -> None:
    item = clean["item_id"].iloc[0]
    rows = clean.index[clean["item_id"] == item]
    broken = clean.drop(index=rows[len(rows) // 2])
    assert "no_gaps_after_first_sale" in _validate(broken, synthetic_dataset)


def test_negative_sales_fail(clean: pd.DataFrame, synthetic_dataset: DataConfig) -> None:
    broken = clean.copy()
    broken.loc[10, "sales"] = -1
    assert "sales_non_negative_integer" in _validate(broken, synthetic_dataset)


def test_series_starting_with_zero_fails(
    clean: pd.DataFrame, synthetic_dataset: DataConfig
) -> None:
    broken = clean.copy()
    first = broken.groupby("item_id")["d_num"].idxmin().iloc[0]
    broken.loc[first, "sales"] = 0
    assert "series_start_at_first_sale" in _validate(broken, synthetic_dataset)


def test_wrong_end_date_fails(clean: pd.DataFrame, synthetic_dataset: DataConfig) -> None:
    broken = clean[clean["d_num"] < clean["d_num"].max()]
    failures = _validate(broken, synthetic_dataset)
    assert "date_range" in failures and "every_item_reaches_last_day" in failures


def test_date_index_mismatch_fails(clean: pd.DataFrame, synthetic_dataset: DataConfig) -> None:
    broken = clean.copy()
    broken.loc[3, "date"] = date(2000, 1, 1)
    assert "d_num_matches_date" in _validate(broken, synthetic_dataset)


def test_out_of_scope_rows_fail(clean: pd.DataFrame, synthetic_dataset: DataConfig) -> None:
    broken = clean.copy()
    broken.loc[0, "store_id"] = "TX_1"
    assert "scope" in _validate(broken, synthetic_dataset)


def test_missing_column_fails_fast(clean: pd.DataFrame, synthetic_dataset: DataConfig) -> None:
    assert _validate(clean.drop(columns=["sell_price"]), synthetic_dataset) == ["columns_present"]


def test_raise_if_failed_lists_every_failure(
    clean: pd.DataFrame, synthetic_dataset: DataConfig
) -> None:
    broken = clean.copy()
    broken.loc[10, "sales"] = -1
    broken.loc[0, "store_id"] = "TX_1"
    report = validate_sales(
        broken,
        store_id="CA_1",
        cat_id="FOODS",
        first_date=synthetic_dataset.first_date,
        last_date=synthetic_dataset.last_date,
    )
    with pytest.raises(DataValidationError) as info:
        report.raise_if_failed()
    assert "scope" in str(info.value) and "sales_non_negative_integer" in str(info.value)
