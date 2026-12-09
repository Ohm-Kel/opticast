"""``run_baselines`` end to end on synthetic data (needs DuckDB and pyarrow)."""

from __future__ import annotations

from pathlib import Path

import pytest

from opticast.config import (
    BacktestConfig,
    Fold,
    load_data_config,
    load_forecast_config,
    load_inventory_config,
)
from opticast.data.synthetic import SyntheticSpec, synthetic_config, write_raw_files

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

from opticast.backtest.stage import run_baselines
from opticast.data.ingest import run_ingest

FOLDS = (
    Fold("F1", 176, 177, 204, "validation"),
    Fold("F2", 204, 205, 232, "validation"),
    Fold("F3", 232, 233, 260, "validation"),
    Fold("F4", 260, 261, 288, "test"),
)


def test_baselines_stage_writes_results_and_report(tmp_path: Path, repo_root: Path) -> None:
    spec = SyntheticSpec(n_days=260, items_per_dept=3, seed=4)
    data_cfg = synthetic_config(load_data_config(repo_root), spec, tmp_path / "data")
    write_raw_files(spec, data_cfg.paths.raw_dir)
    run_ingest(data_cfg)
    backtest = BacktestConfig(horizon=28, folds=FOLDS, eda_max_d=176)
    work = tmp_path / "repo"
    results = run_baselines(
        data_cfg,
        backtest,
        load_forecast_config(repo_root),
        load_inventory_config(repo_root),
        repo_root=work,
    )
    assert set(results["model"]) == {"seasonal_naive", "croston_sba", "empirical"}
    assert set(results["fold"]) == {"F1", "F2", "F3"}  # never F4
    report = (work / "reports" / "validation" / "baselines.md").read_text()
    assert "F1-F3 mean" in report
    assert "| F4 |" not in report  # no test-fold rows (the header may mention F4 in prose)
    again = run_baselines(
        data_cfg,
        backtest,
        load_forecast_config(repo_root),
        load_inventory_config(repo_root),
        repo_root=work,
    )
    assert again[again["product"] == "daily"]["cached"].all()  # second run reuses forecasts


def test_lgbm_stages_on_synthetic_data(tmp_path: Path, repo_root: Path) -> None:
    pytest.importorskip("lightgbm")
    from opticast.models.lgbm import LgbmSettings  # noqa: PLC0415
    from opticast.models.lgbm_stage import run_benchmark, run_lgbm_daily  # noqa: PLC0415

    spec = SyntheticSpec(n_days=260, items_per_dept=3, seed=4)
    data_cfg = synthetic_config(load_data_config(repo_root), spec, tmp_path / "data")
    write_raw_files(spec, data_cfg.paths.raw_dir)
    run_ingest(data_cfg)
    backtest = BacktestConfig(horizon=28, folds=FOLDS, eda_max_d=176)
    settings = LgbmSettings(
        params={"learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 5},
        train_window_days=90,
        valid_days=14,
        num_boost_round=30,
        early_stopping_rounds=5,
        num_threads=1,
        tweedie_powers=(1.1, 1.5),
    )
    work = tmp_path / "repo"
    bench = run_benchmark(
        data_cfg,
        backtest,
        settings,
        load_forecast_config(repo_root),
        load_inventory_config(repo_root),
        repo_root=work,
    )
    assert bench["point_wall_s"] > 0 and bench["daily_grid_fits"] == 2 * 3 + 7 * 3
    results = run_lgbm_daily(
        data_cfg, backtest, settings, load_forecast_config(repo_root), repo_root=work
    )
    assert set(results["fold"]) == {"F1", "F2", "F3"}
    assert (work / "artifacts" / "results" / "lgbm_selection.json").is_file()
    assert (
        "Tweedie power selected" in (work / "reports" / "validation" / "lgbm_daily.md").read_text()
    )
