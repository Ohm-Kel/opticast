from __future__ import annotations

import numpy as np
import pytest

from opticast.eda.decompose import usable_periods


def test_periods_need_two_full_cycles() -> None:
    assert usable_periods(800, [365, 7]) == [7, 365]
    assert usable_periods(729, [7, 365]) == [7]
    assert usable_periods(10, [7, 365]) == []


def test_mstl_components_reconstruct_series() -> None:
    pytest.importorskip("statsforecast")
    from opticast.eda.decompose import mstl_decompose, variance_shares  # noqa: PLC0415

    t = np.arange(800)
    series = 100 + 0.02 * t + 10 * np.sin(2 * np.pi * t / 7) + 5 * np.sin(2 * np.pi * t / 365)
    parts = mstl_decompose(series, [7, 365])
    assert list(parts.columns) == ["data", "trend", "seasonal_7", "seasonal_365", "remainder"]
    rebuilt = parts["trend"] + parts["seasonal_7"] + parts["seasonal_365"] + parts["remainder"]
    np.testing.assert_allclose(rebuilt, series, rtol=1e-6)
    shares = variance_shares(parts)
    assert shares["seasonal_7"] > shares["seasonal_365"] > shares["remainder"]
