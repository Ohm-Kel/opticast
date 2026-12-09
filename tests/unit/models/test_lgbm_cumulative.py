"""LightGBM P-day (cumulative) quantile model tests (need lightgbm; run in CI and on the Mac)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from helpers import reference_transform
from opticast.config import DataConfig
from opticast.forecasting.quantiles import quantile_columns
from opticast.models.base import LookAheadError

lgb = pytest.importorskip("lightgbm")

from opticast.models.lgbm import LgbmSettings  # noqa: E402
from opticast.models.lgbm_cumulative import LightGBMCumulative  # noqa: E402

LEVELS = [0.5, 0.8, 0.9]
CUTOFF = 90
P = 10


def _settings() -> LgbmSettings:
    return LgbmSettings(
        params={"learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 5},
        train_window_days=60,
        valid_days=21,
        num_boost_round=40,
        early_stopping_rounds=5,
        num_threads=1,
        seed=3,
    )


@pytest.fixture
def sales(synthetic_dataset: DataConfig) -> pd.DataFrame:
    cfg = synthetic_dataset
    return reference_transform(cfg.paths.raw_dir, cfg.store_id, cfg.cat_id)


def _model(sales: pd.DataFrame) -> LightGBMCumulative:
    model = LightGBMCumulative(sales.drop(columns="sales"), _settings())
    model.begin_fold(CUTOFF)
    return model


def _at(model: LightGBMCumulative, sales: pd.DataFrame, origin: int) -> pd.DataFrame:
    return model.forecast_period(sales[sales["d_num"] <= origin], origin, P, LEVELS)


def test_output_is_one_sorted_non_negative_row_per_item(sales: pd.DataFrame) -> None:
    fc = _at(_model(sales), sales, CUTOFF)
    q = fc[quantile_columns(LEVELS)].to_numpy()
    assert fc["item_id"].is_unique and set(fc["P"]) == {P} and set(fc["origin_d"]) == {CUTOFF}
    assert (q >= 0).all() and (np.diff(q, axis=1) >= 0).all()
    assert (fc["point"] == fc["q0.500"]).all()


def test_fit_ignores_everything_after_the_cutoff(sales: pd.DataFrame) -> None:
    reference = _at(_model(sales), sales, CUTOFF)
    perturbed = sales.copy()
    late = perturbed["d_num"] > CUTOFF
    perturbed.loc[late, "sales"] = np.random.default_rng(1).integers(0, 500, late.sum())
    model = _model(perturbed)
    _at(model, perturbed, CUTOFF + 7)  # fits first at a later origin, with later sales known
    again = _at(model, perturbed, CUTOFF)
    pd.testing.assert_frame_equal(reference, again)


def test_later_origins_use_newer_sales_without_refitting(sales: pd.DataFrame) -> None:
    model = _model(sales)
    _at(model, sales, CUTOFF)
    fits = len(model.fits)
    _at(model, sales, CUTOFF + 7)
    assert len(model.fits) == fits == len(LEVELS)


def test_identical_predictions_on_rerun(sales: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(
        _at(_model(sales), sales, CUTOFF), _at(_model(sales), sales, CUTOFF)
    )


def test_guards(sales: pd.DataFrame) -> None:
    model = LightGBMCumulative(sales.drop(columns="sales"), _settings())
    with pytest.raises(RuntimeError, match="begin_fold"):
        _at(model, sales, CUTOFF)
    model.begin_fold(CUTOFF)
    with pytest.raises(LookAheadError):
        _at(model, sales, CUTOFF - 7)
    with pytest.raises(LookAheadError):
        model.forecast_period(sales[sales["d_num"] <= CUTOFF + 3], CUTOFF, P, LEVELS)
    with pytest.raises(ValueError, match="origin_stride"):
        LightGBMCumulative(sales.drop(columns="sales"), _settings(), origin_stride=0)
