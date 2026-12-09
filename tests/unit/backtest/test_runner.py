"""Runner on synthetic data with short folds (no DuckDB, pyarrow or MLflow needed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from helpers import reference_transform
from opticast.backtest.runner import BacktestSettings, run_backtest
from opticast.config import DataConfig, Fold
from opticast.models.croston_sba import CrostonSBA
from opticast.models.empirical import EmpiricalQuantile

DAILY = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
PERIOD = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99]
FOLDS = [Fold("F1", 64, 65, 92, "validation"), Fold("F2", 92, 93, 120, "validation")]


class ListTracker:
    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []

    def log_run(
        self, run_name: str, params: dict[str, Any], metrics: dict[str, float], tags: dict[str, str]
    ) -> None:
        self.runs.append({"name": run_name, "params": params, "metrics": metrics, "tags": tags})


@pytest.fixture
def sales(synthetic_dataset: DataConfig) -> pd.DataFrame:
    cfg = synthetic_dataset
    return reference_transform(cfg.paths.raw_dir, cfg.store_id, cfg.cat_id)


def _settings() -> BacktestSettings:
    return BacktestSettings(
        horizon=28,
        daily_levels=DAILY,
        protection_levels=PERIOD,
        protection_periods=[10],
        data_hash="test",
    )


def test_runner_scores_daily_and_period_products(sales: pd.DataFrame) -> None:
    tracker = ListTracker()
    results = run_backtest(CrostonSBA(window=60), sales, FOLDS, _settings(), tracker=tracker)
    assert set(results["product"]) == {"daily", "period"}
    daily = results[results["product"] == "daily"]
    assert daily["coverage_90"].between(0, 1).all()
    assert daily["forecast_wall_s"].gt(0).all()
    period = results[results["product"] == "period"]
    assert period["hit_0.990"].ge(period["hit_0.500"]).all()  # monotone hit rates
    assert len(tracker.runs) == len(results)
    assert all(run["tags"]["stage"] == "validation" for run in tracker.runs)


def test_runner_refuses_the_test_fold(sales: pd.DataFrame) -> None:
    with pytest.raises(PermissionError, match="test fold"):
        run_backtest(EmpiricalQuantile(), sales, [Fold("F4", 92, 93, 120, "test")], _settings())


def test_period_scoring_uses_only_targets_inside_the_window(sales: pd.DataFrame) -> None:
    # A huge value just after F2's window must not change F2's period metrics.
    base = run_backtest(EmpiricalQuantile(window=60), sales, FOLDS[1:], _settings())
    bumped = sales.copy()
    bumped.loc[bumped["d_num"] == 121, "sales"] = 10_000
    moved = run_backtest(EmpiricalQuantile(window=60), bumped, FOLDS[1:], _settings())
    cols = ["scaled_pinball", "hit_0.900"]
    pd.testing.assert_frame_equal(
        base[base["product"] == "period"][cols].reset_index(drop=True),
        moved[moved["product"] == "period"][cols].reset_index(drop=True),
    )


def test_mlflow_tracker_logs_to_sqlite(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    from opticast.tracking import MlflowTracker  # noqa: PLC0415

    uri = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    tracker = MlflowTracker("test-exp", tmp_path, tracking_uri=uri)
    tracker.log_run("r1", {"model": "x"}, {"wrmsse": 1.0}, {"stage": "validation"})
    runs = mlflow.search_runs(experiment_names=["test-exp"])
    assert len(runs) == 1 and runs["metrics.wrmsse"].iloc[0] == 1.0


def test_models_without_period_product_are_skipped(sales: pd.DataFrame) -> None:
    from opticast.models.seasonal_naive import SeasonalNaive  # noqa: PLC0415

    results = run_backtest(SeasonalNaive(window=60), sales, FOLDS, _settings())
    assert set(results["product"]) == {"daily"}
