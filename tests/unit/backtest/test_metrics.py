from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from opticast.backtest.metrics import (
    central_intervals,
    interval_metrics,
    naive_scales,
    pinball,
    point_metrics,
    quantile_grid_cdf,
    quantile_metrics,
    randomised_pit,
)


def test_pinball_hand_values() -> None:
    assert pinball(np.array([5.0]), np.array([3.0]), 0.9)[0] == pytest.approx(1.8)
    assert pinball(np.array([1.0]), np.array([3.0]), 0.9)[0] == pytest.approx(0.2)
    assert pinball(np.array([3.0]), np.array([3.0]), 0.5)[0] == 0.0


def _history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": ["A"] * 4 + ["B"] * 4,
            "d_num": [1, 2, 3, 4] * 2,
            "sales": [1, 3, 1, 3, 2, 2, 2, 2],
        }
    )


def test_naive_scales() -> None:
    scales = naive_scales(_history()).set_index("item_id")
    assert scales.loc["A", "mse_scale"] == pytest.approx(4.0)  # diffs 2, -2, 2
    assert scales.loc["A", "mae_scale"] == pytest.approx(2.0)
    assert scales.loc["B", "mse_scale"] == 0.0


def test_rmsse_and_wrmsse_hand_values() -> None:
    history = pd.DataFrame(
        {"item_id": ["A"] * 3 + ["C"] * 3, "d_num": [1, 2, 3] * 2, "sales": [0, 2, 0, 0, 2, 0]}
    )  # both scales = 4
    scales = naive_scales(history)
    frame = pd.DataFrame(
        {"item_id": ["A", "A", "C", "C"], "y": [0.0, 0.0, 0.0, 0.0], "point": [2.0, 2.0, 6.0, 6.0]}
    )
    weights = pd.Series({"A": 1.0, "C": 3.0})
    metrics = point_metrics(frame, scales, weights)
    # RMSSE_A = sqrt(4/4) = 1; RMSSE_C = sqrt(36/4) = 3; WRMSSE = (1*1 + 3*3)/4 = 2.5
    assert metrics["rmsse_mean"] == pytest.approx(2.0)
    assert metrics["wrmsse"] == pytest.approx(2.5)
    assert metrics["bias"] == pytest.approx(4.0)


def test_zero_scale_items_are_excluded() -> None:
    frame = pd.DataFrame({"item_id": ["B"], "y": [1.0], "point": [2.0]})
    metrics = point_metrics(frame, naive_scales(_history()), pd.Series({"B": 1.0}))
    assert metrics["items_scored"] == 0.0


def test_scaled_pinball_uses_mae_scale() -> None:
    frame = pd.DataFrame({"item_id": ["A"], "y": [5.0], "q0.900": [3.0]})
    metrics = quantile_metrics(frame, naive_scales(_history()), [0.9], ["q0.900"])
    assert metrics["scaled_pinball"] == pytest.approx(1.8 / 2.0)


def test_intervals_are_inclusive_and_degenerate_share_reported() -> None:
    frame = pd.DataFrame({"y": [0, 0, 3, 5], "lo": [0, 0, 1, 1], "hi": [0, 2, 3, 4]})
    out = interval_metrics(frame, "lo", "hi", 0.9)
    assert out["coverage_90"] == 0.75  # 0 in [0,0], 0 in [0,2], 3 in [1,3]; 5 not in [1,4]
    assert out["degenerate_share_90"] == 0.25
    assert out["coverage_nondegenerate_90"] == pytest.approx(2 / 3)


def test_central_intervals_from_daily_levels() -> None:
    levels = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    assert central_intervals(levels) == [(0.5, 0.25, 0.75), (0.8, 0.1, 0.9), (0.9, 0.05, 0.95)]


def test_randomised_pit_is_uniform_for_a_correct_count_forecast() -> None:
    rng = np.random.default_rng(0)
    lam = 3.0
    y = rng.poisson(lam, size=40_000)
    pmf = [math.exp(-lam) * lam**k / math.factorial(k) for k in range(60)]
    table = np.cumsum(pmf)

    def cdf(x: np.ndarray) -> np.ndarray:
        return table[np.clip(x.astype(int), 0, 59)]

    pit = randomised_pit(y, cdf, rng)
    shares = np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit)
    assert np.allclose(shares, 0.1, atol=0.01)
    plain = cdf(y.astype(float))  # the non-randomised PIT is visibly not uniform
    assert not np.allclose(np.histogram(plain, bins=10, range=(0, 1))[0] / len(y), 0.1, atol=0.01)


def test_quantile_grid_cdf_steps() -> None:
    cdf = quantile_grid_cdf(np.array([[1.0, 2.0, 3.0]] * 3), [0.1, 0.5, 0.9])
    assert cdf(np.array([0.0, 2.0, 5.0])).tolist() == [0.0, 0.5, 0.9]
