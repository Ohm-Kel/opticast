"""``run_quantiles`` end to end on synthetic data (needs DuckDB and pyarrow)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from opticast.config import (
    BacktestConfig,
    Fold,
    load_data_config,
    load_forecast_config,
)
from opticast.data.synthetic import SyntheticSpec, synthetic_config, write_raw_files

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

from opticast.backtest.runner import BacktestSettings
from opticast.calibration.stage import ModelRun, QuantileInputs, run_quantiles
from opticast.data.ingest import run_ingest
from opticast.models.croston_sba import CrostonSBA
from opticast.models.empirical import EmpiricalQuantile

FOLDS = (
    Fold("F1", 176, 177, 204, "validation"),
    Fold("F2", 204, 205, 232, "validation"),
    Fold("F3", 232, 233, 260, "validation"),
    Fold("F4", 260, 261, 288, "test"),
)
F0 = Fold("F0", 148, 149, 176, "calibration")
SOURCES = {"F1": ("F0",), "F2": ("F1",), "F3": ("F1", "F2"), "F4": ("F1", "F2", "F3")}


def _setup(tmp_path: Path, repo_root: Path) -> tuple[object, BacktestConfig]:
    spec = SyntheticSpec(n_days=260, items_per_dept=3, seed=4)
    data_cfg = synthetic_config(load_data_config(repo_root), spec, tmp_path / "data")
    write_raw_files(spec, data_cfg.paths.raw_dir)
    run_ingest(data_cfg)
    backtest = BacktestConfig(
        horizon=28, folds=FOLDS, eda_max_d=176, calibration_fold=F0, calibration_sources=SOURCES
    )
    return data_cfg, backtest


def test_quantiles_stage_scores_raw_and_rolling_conformal(tmp_path: Path, repo_root: Path) -> None:
    data_cfg, backtest = _setup(tmp_path, repo_root)
    forecast = load_forecast_config(repo_root)
    settings = BacktestSettings(
        horizon=28,
        daily_levels=forecast.daily_levels,
        protection_levels=forecast.protection_levels,
        protection_periods=[10],
        data_hash="synthetic",
    )
    inputs = QuantileInputs(
        runs=[
            ModelRun(CrostonSBA(window=120), settings),
            ModelRun(EmpiricalQuantile(window=120), settings),
        ]
    )
    work = tmp_path / "repo"
    results, decision = run_quantiles(
        data_cfg, backtest, forecast, repo_root=work, periods=[10], inputs=inputs
    )
    assert set(results["fold"]) == {"F1", "F2", "F3"}  # F0 only calibrates; F4 never read
    counts = results.groupby(["model", "product", "fold"])["variant"].nunique()
    assert (counts == 2).all()  # raw and conformal for every fold, F1 included (from F0)
    assert {d["product"] for d in decision["decisions"]} == {"daily", "period"}

    frozen = yaml.safe_load((work / "configs" / "frozen" / "conformal.yaml").read_text())
    assert frozen["periods"] == [10] and len(frozen["decisions"]) == 4
    report = (work / "reports" / "validation" / "quantiles.md").read_text()
    assert "Conformal decision" in report and "F1-F3 mean" in report and "| F4 |" not in report
    assert "croston_sba (conformal)" in report


def test_quantiles_stage_with_the_cumulative_model(tmp_path: Path, repo_root: Path) -> None:
    pytest.importorskip("lightgbm")
    from opticast.data.loader import load_sales  # noqa: PLC0415
    from opticast.models.lgbm import LgbmSettings  # noqa: PLC0415
    from opticast.models.lgbm_cumulative import LightGBMCumulative  # noqa: PLC0415
    from opticast.models.lgbm_stage import covariates_of  # noqa: PLC0415

    data_cfg, backtest = _setup(tmp_path, repo_root)
    forecast = load_forecast_config(repo_root)
    sales = load_sales(260, data_config=data_cfg, backtest_config=backtest)
    lgbm = LgbmSettings(
        params={"learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 5},
        train_window_days=90,
        valid_days=21,
        num_boost_round=30,
        early_stopping_rounds=5,
        num_threads=1,
    )
    model = LightGBMCumulative(covariates_of(sales), lgbm)
    settings = BacktestSettings(
        horizon=28,
        daily_levels=forecast.daily_levels,
        protection_levels=forecast.protection_levels,
        protection_periods=[10],
        data_hash="synthetic",
    )
    inputs = QuantileInputs(runs=[ModelRun(model, settings)], cumulative_fits=model.fits)
    work = tmp_path / "repo"
    results, _ = run_quantiles(
        data_cfg, backtest, forecast, repo_root=work, periods=[10], inputs=inputs
    )
    assert set(results["product"]) == {"period"}
    assert len(model.fits) == 4 * len(forecast.protection_levels)  # F0-F3, one fit per level
    report = (work / "reports" / "validation" / "quantiles.md").read_text()
    assert "P10.q0.9" in report
