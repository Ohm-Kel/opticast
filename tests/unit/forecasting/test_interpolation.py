"""Interpolation, clamping, rounding and clipping of quantile grids (docs/SPEC.md)."""

import numpy as np
import pytest

from opticast.forecasting.quantiles import (
    interpolate_level,
    order_up_to,
    sample_order_up_to,
)

LEVELS = [0.5, 0.8, 0.9]


def test_interpolates_linearly_between_bracketing_levels() -> None:
    grid = np.array([[2.0, 5.0, 9.0]])
    result = interpolate_level(grid, LEVELS, 0.85)
    assert result.values[0] == pytest.approx(7.0)  # halfway between 5 and 9
    assert not result.clamped


def test_grid_level_returns_grid_value_exactly() -> None:
    grid = np.array([[2.0, 5.0, 9.0]])
    assert interpolate_level(grid, LEVELS, 0.8).values[0] == pytest.approx(5.0)
    assert interpolate_level(grid, LEVELS, 0.9).values[0] == pytest.approx(9.0)


def test_crossing_grid_is_sorted_before_interpolating() -> None:
    grid = np.array([[5.0, 2.0, 9.0]])  # crossing: q0.5 > q0.8
    assert interpolate_level(grid, LEVELS, 0.5).values[0] == pytest.approx(2.0)


@pytest.mark.parametrize(("tau", "expected"), [(0.3, 2.0), (0.99, 9.0)])
def test_out_of_grid_tau_is_clamped_and_flagged(tau: float, expected: float) -> None:
    result = interpolate_level(np.array([[2.0, 5.0, 9.0]]), LEVELS, tau)
    assert result.clamped
    assert result.values[0] == pytest.approx(expected)
    assert result.tau_used in (0.5, 0.9)


def test_order_up_to_rounds_up_and_ignores_float_noise() -> None:
    grid = np.array([[2.0, 5.0, 9.0], [0.0, 0.0, 0.2], [3.0, 3.0 + 1e-12, 4.0]])
    result = order_up_to(grid, LEVELS, 0.8)
    assert result.values.tolist() == [5.0, 0.0, 3.0]
    assert order_up_to(np.array([[2.0, 5.0, 9.0]]), LEVELS, 0.81).values[0] == 6.0


def test_order_up_to_is_never_negative() -> None:
    result = order_up_to(np.array([[-3.0, -1.0, -0.5]]), LEVELS, 0.85)
    assert result.values[0] == 0.0


def test_sample_order_up_to_is_smallest_integer_reaching_tau() -> None:
    samples = np.array([0, 0, 1, 1, 2, 3, 3, 4, 6, 10], dtype=float)
    assert sample_order_up_to(samples, 0.5) == 2.0  # ECDF(2) = 0.5
    assert sample_order_up_to(samples, 0.51) == 3.0
    assert sample_order_up_to(samples, 1.0) == 10.0
    assert sample_order_up_to(np.array([]), 0.9) == 0.0


def test_rejects_bad_levels() -> None:
    with pytest.raises(ValueError, match="increasing"):
        interpolate_level(np.zeros((1, 2)), [0.9, 0.5], 0.7)
    with pytest.raises(ValueError, match="columns"):
        interpolate_level(np.zeros((1, 2)), LEVELS, 0.7)
