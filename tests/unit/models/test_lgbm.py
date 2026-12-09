"""LightGBM daily model tests (need lightgbm; run in CI and on the Mac)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from helpers import reference_transform
from opticast.config import DataConfig
from opticast.forecasting.quantiles import quantile_columns
from opticast.models.base import LookAheadError

lgb = pytest.importorskip("lightgbm")

from opticast.models.lgbm import LgbmSettings, LightGBMDaily, QuantileBank  # noqa: E402

LEVELS = [0.1, 0.5, 0.9]
ORIGIN = 100


def _settings() -> LgbmSettings:
    return LgbmSettings(
        params={"learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 5},
        train_window_days=60,
        valid_days=14,
        num_boost_round=40,
        early_stopping_rounds=5,
        num_threads=1,
        seed=3,
    )


@pytest.fixture
def sales(synthetic_dataset: DataConfig) -> pd.DataFrame:
    cfg = synthetic_dataset
    return reference_transform(cfg.paths.raw_dir, cfg.store_id, cfg.cat_id)


def _model(
    sales: pd.DataFrame, bank: QuantileBank | None = None, power: float = 1.3
) -> LightGBMDaily:
    return LightGBMDaily(sales.drop(columns="sales"), _settings(), power, bank)


def _forecast(model: LightGBMDaily, sales: pd.DataFrame) -> pd.DataFrame:
    return model.forecast_daily(sales[sales["d_num"] <= ORIGIN], ORIGIN, 14, LEVELS)


def test_forecast_shape_order_and_non_negativity(sales: pd.DataFrame) -> None:
    fc = _forecast(_model(sales), sales)
    assert fc["horizon"].between(1, 14).all() and fc["target_d"].min() == ORIGIN + 1
    q = fc[quantile_columns(LEVELS)].to_numpy()
    assert (q >= 0).all() and (np.diff(q, axis=1) >= 0).all() and (fc["point"] >= 0).all()


def test_identical_predictions_on_rerun(sales: pd.DataFrame) -> None:
    first = _forecast(_model(sales), sales)
    second = _forecast(_model(sales), sales)
    pd.testing.assert_frame_equal(first, second)


def test_training_rows_end_at_the_origin(sales: pd.DataFrame) -> None:
    model = _model(sales)
    train, future = model._frames(sales[sales["d_num"] <= ORIGIN], ORIGIN, 14)
    assert train["d_num"].max() == ORIGIN and future["d_num"].min() == ORIGIN + 1
    assert future["sales"].isna().all()


def test_refuses_future_history(sales: pd.DataFrame) -> None:
    with pytest.raises(LookAheadError):
        _model(sales).forecast_daily(sales, ORIGIN, 14, LEVELS)


def test_quantile_models_are_shared_across_tweedie_variants(sales: pd.DataFrame) -> None:
    bank = QuantileBank()
    a, b = _model(sales, bank, 1.1), _model(sales, bank, 1.5)
    _forecast(a, sales)
    _forecast(b, sales)
    assert sum(f.label != "point" for f in a.fits) == len(LEVELS)
    assert sum(f.label != "point" for f in b.fits) == 0  # reused from the bank
    assert a.name == "lgbm_tweedie_1.1" and a.cache_config != b.cache_config
