"""End-to-end DuckDB pipeline tests on synthetic raw files (need DuckDB and pyarrow)."""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest

from helpers import reference_transform
from opticast.config import DataConfig
from opticast.data.synthetic import SyntheticSpec

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

from opticast.data.ingest import IngestError, run_ingest
from opticast.data.validate import DataValidationError

pytestmark = pytest.mark.sql


def test_sql_matches_independent_pandas_implementation(synthetic_dataset: DataConfig) -> None:
    cfg = synthetic_dataset
    result = run_ingest(cfg)
    produced = pd.read_parquet(result.processed_file)
    expected = reference_transform(cfg.paths.raw_dir, cfg.store_id, cfg.cat_id)
    produced["date"] = pd.to_datetime(produced["date"]).dt.date
    for column in ("event_name_1", "event_type_1", "event_name_2", "event_type_2"):
        produced[column] = produced[column].astype(object).where(produced[column].notna(), None)
        expected[column] = expected[column].astype(object).where(expected[column].notna(), None)
    pd.testing.assert_frame_equal(produced, expected, check_dtype=False)


def test_scope_filter_and_manifest(synthetic_dataset: DataConfig, spec: SyntheticSpec) -> None:
    result = run_ingest(synthetic_dataset)
    manifest = json.loads(result.manifest_file.read_text())
    assert manifest["raw_items"] == spec.scope_items
    assert manifest["scope"] == {"store_id": "CA_1", "cat_id": "FOODS"}
    assert set(manifest["raw_sha256"]) == {
        "calendar.csv",
        "sales_train_evaluation.csv",
        "sell_prices.csv",
    }
    assert all(check["passed"] for check in manifest["checks"])
    produced = pd.read_parquet(result.processed_file)
    assert set(produced["store_id"]) == {"CA_1"} and set(produced["cat_id"]) == {"FOODS"}


def test_content_hash_is_reproducible(synthetic_dataset: DataConfig) -> None:
    first = run_ingest(synthetic_dataset).manifest["processed_content_sha256"]
    second = run_ingest(synthetic_dataset).manifest["processed_content_sha256"]
    assert first == second


def test_missing_raw_file_writes_nothing(synthetic_dataset: DataConfig) -> None:
    synthetic_dataset.paths.prices_csv.unlink()
    with pytest.raises(IngestError, match="Missing raw files"):
        run_ingest(synthetic_dataset)
    assert not synthetic_dataset.paths.processed_file.exists()


def test_failed_validation_writes_nothing(synthetic_dataset: DataConfig) -> None:
    wrong_count = replace(synthetic_dataset, expected_raw_items=999)
    with pytest.raises(DataValidationError, match="raw_item_count"):
        run_ingest(wrong_count)
    assert not wrong_count.paths.processed_file.exists()
