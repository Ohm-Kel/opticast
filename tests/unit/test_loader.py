from __future__ import annotations

import json
from pathlib import Path

import pytest

from opticast.config import BacktestConfig, load_backtest_config
from opticast.data.loader import (
    EdaBoundaryError,
    TestSetAccessError,
    append_audit,
    load_eda_sales,
    resolve_read_limit,
)


@pytest.fixture
def backtest(repo_root: Path) -> BacktestConfig:
    return load_backtest_config(repo_root)


def test_default_stops_before_test_fold(backtest: BacktestConfig) -> None:
    assert resolve_read_limit(None, allow_test=False, backtest=backtest, last_d=1941) == 1913


def test_last_validation_day_allowed(backtest: BacktestConfig) -> None:
    assert resolve_read_limit(1913, allow_test=False, backtest=backtest, last_d=1941) == 1913


@pytest.mark.parametrize("until_d", [1914, 1930, 1941])
def test_any_test_day_refused_without_flag(backtest: BacktestConfig, until_d: int) -> None:
    with pytest.raises(TestSetAccessError, match="test fold"):
        resolve_read_limit(until_d, allow_test=False, backtest=backtest, last_d=1941)


def test_flag_opens_test_fold(backtest: BacktestConfig) -> None:
    assert resolve_read_limit(None, allow_test=True, backtest=backtest, last_d=1941) == 1941
    assert resolve_read_limit(1920, allow_test=True, backtest=backtest, last_d=1941) == 1920


def test_limit_never_exceeds_available_data(backtest: BacktestConfig) -> None:
    assert resolve_read_limit(1900, allow_test=False, backtest=backtest, last_d=120) == 120


def test_invalid_day_rejected(backtest: BacktestConfig) -> None:
    with pytest.raises(ValueError):
        resolve_read_limit(0, allow_test=False, backtest=backtest, last_d=1941)


def test_audit_log_records_every_read(tmp_path: Path) -> None:
    append_audit(tmp_path, until_d=1829, allow_test=False, caller="eda")
    append_audit(tmp_path, until_d=1941, allow_test=True, caller="evaluate_test")
    lines = (tmp_path / "loader_access.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    assert [r["until_d"] for r in records] == [1829, 1941]
    assert records[1]["allow_test"] is True


def test_eda_cannot_read_past_its_boundary(backtest: BacktestConfig) -> None:
    with pytest.raises(EdaBoundaryError, match="d_1829"):
        load_eda_sales(1830, backtest_config=backtest)
