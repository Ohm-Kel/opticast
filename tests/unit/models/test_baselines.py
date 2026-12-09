from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from opticast.forecasting.quantiles import quantile_columns
from opticast.models.base import LookAheadError, rolling_sums
from opticast.models.croston_sba import CrostonSBA, sba_filter
from opticast.models.empirical import EmpiricalQuantile
from opticast.models.seasonal_naive import SeasonalNaive

DAILY = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
PERIOD = [0.50, 0.80, 0.90, 0.99]


def _history(values: dict[str, list[float]], start: int = 1) -> pd.DataFrame:
    rows = [(item, start + i, v) for item, vs in values.items() for i, v in enumerate(vs)]
    return pd.DataFrame(rows, columns=["item_id", "d_num", "sales"])


@pytest.fixture
def history() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    smooth = list(rng.poisson(4, 120).astype(float))
    sparse = list((rng.poisson(3, 120) * (rng.random(120) > 0.6)).astype(float))
    sparse[0] = 2.0  # series start at a sale
    return _history({"A": smooth, "B": sparse})


def test_sba_hand_example() -> None:
    fitted, final = sba_filter(np.array([[2.0, 0.0, 0.0, 4.0]]), alpha=0.1)
    assert np.isnan(fitted[0, 0])
    assert fitted[0, 1:].tolist() == pytest.approx([1.9, 1.9, 1.9])  # 0.95 * 2 / 1
    # z = 2 + 0.1*(4-2) = 2.2; p = 1 + 0.1*(3-1) = 1.2; f = 0.95 * 2.2 / 1.2
    assert final[0] == pytest.approx(0.95 * 2.2 / 1.2)


def test_sba_ignores_days_before_launch() -> None:
    _, with_nan = sba_filter(np.array([[np.nan, np.nan, 2.0, 0.0, 0.0, 4.0]]))
    _, without = sba_filter(np.array([[2.0, 0.0, 0.0, 4.0]]))
    assert with_nan[0] == pytest.approx(without[0])


def test_sba_matches_statsforecast() -> None:
    sf = pytest.importorskip("statsforecast.models")
    rng = np.random.default_rng(7)
    y = (rng.poisson(2, 300) * (rng.random(300) > 0.5)).astype(float)
    y[0] = 3.0
    expected = sf.CrostonSBA().forecast(y=y, h=1)["mean"][0]
    _, final = sba_filter(y[None, :], alpha=0.1)
    assert final[0] == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("model", [SeasonalNaive(), CrostonSBA(), EmpiricalQuantile()])
def test_daily_forecasts_are_ordered_non_negative_and_complete(
    model: object, history: pd.DataFrame
) -> None:
    fc = model.forecast_daily(history, 120, 28, DAILY)  # type: ignore[attr-defined]
    assert len(fc) == 2 * 28 and set(fc["horizon"]) == set(range(1, 29))
    q = fc[quantile_columns(DAILY)].to_numpy()
    assert (q >= 0).all() and (np.diff(q, axis=1) >= 0).all()
    assert (fc["point"] >= 0).all()


@pytest.mark.parametrize("model", [SeasonalNaive(), CrostonSBA(), EmpiricalQuantile()])
def test_models_refuse_future_data(model: object, history: pd.DataFrame) -> None:
    with pytest.raises(LookAheadError):
        model.forecast_daily(history, 100, 28, DAILY)  # type: ignore[attr-defined]


def test_seasonal_naive_repeats_last_week(history: pd.DataFrame) -> None:
    fc = SeasonalNaive().forecast_daily(history, 120, 14, DAILY).set_index(["item_id", "horizon"])
    a = history[history["item_id"] == "A"].set_index("d_num")["sales"]
    assert fc.loc[("A", 1), "point"] == a[114]  # h=1 -> day 121 - 7
    assert fc.loc[("A", 8), "point"] == a[114]  # h=8 -> day 128 - 14


def test_empirical_daily_quantiles_are_inverse_ecdf() -> None:
    values = [0, 0, 1, 1, 2, 5, 9, 9, 9, 10]
    fc = EmpiricalQuantile(window=10).forecast_daily(_history({"A": values}), 10, 1, [0.5, 0.9])
    assert fc["q0.500"].iloc[0] == 2.0  # smallest x with ECDF >= 0.5
    assert fc["q0.900"].iloc[0] == 9.0


def test_empirical_period_uses_only_windows_ending_by_origin() -> None:
    values = [1.0] * 30
    hist = _history({"A": values})
    fc = EmpiricalQuantile(window=30).forecast_period(hist, 30, 10, PERIOD)
    assert fc["point"].iloc[0] == 10.0 and fc["q0.990"].iloc[0] == 10.0
    sums = rolling_sums(np.array([values]), 10)
    assert sums.shape[1] == 21  # 30 - 10 + 1 complete windows, all inside the history


def test_sba_period_point_is_p_times_rate(history: pd.DataFrame) -> None:
    daily = CrostonSBA().forecast_daily(history, 120, 1, DAILY).set_index("item_id")
    period = CrostonSBA().forecast_period(history, 120, 10, PERIOD).set_index("item_id")
    assert period["point"].to_numpy() == pytest.approx(10 * daily["point"].to_numpy())


def test_rolling_sums_require_complete_windows() -> None:
    sums = rolling_sums(np.array([[np.nan, 1.0, 2.0, 3.0]]), 2)
    assert np.isnan(sums[0, 0]) and sums[0, 1:].tolist() == [3.0, 5.0]


def test_seasonal_naive_has_no_period_product(history: pd.DataFrame) -> None:
    assert SeasonalNaive().forecast_period(history, 120, 10, PERIOD) is None
