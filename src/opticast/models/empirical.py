"""Empirical quantile baseline: no model, just the item's own recent distribution.

Daily: quantiles of the item's daily sales over the trailing window (inverse ECDF).
P-day: inverse ECDF of the overlapping P-day sums inside the trailing window, using only
windows that end on or before the origin. Point forecasts are the corresponding means.

The 2021 M5 study found simple empirical methods hard to beat for inventory performance, so
this baseline is the comparator for H2.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from opticast.models.base import (
    daily_frame,
    history_matrix,
    period_frame,
    rolling_sums,
    row_means,
    row_quantiles,
)


class EmpiricalQuantile:
    """Trailing-window empirical distribution forecaster."""

    name = "empirical"

    def __init__(self, window: int = 365) -> None:
        self.window = window

    @property
    def cache_config(self) -> dict[str, object]:
        return {"window": self.window}

    def forecast_daily(
        self, history: pd.DataFrame, origin_d: int, horizon: int, levels: Sequence[float]
    ) -> pd.DataFrame:
        mat = history_matrix(history, origin_d, window=self.window)
        q = row_quantiles(mat.values, levels)
        mean = row_means(mat.values)
        point = np.repeat(mean[:, None], horizon, axis=1)
        quant = np.repeat(q[:, None, :], horizon, axis=1)
        return daily_frame(mat.items, origin_d, horizon, point, quant, levels)

    def forecast_period(
        self, history: pd.DataFrame, origin_d: int, protection_period: int, levels: Sequence[float]
    ) -> pd.DataFrame:
        mat = history_matrix(history, origin_d, window=self.window)
        sums = rolling_sums(mat.values, protection_period)  # every window ends <= origin
        q = row_quantiles(sums, levels)
        mean = row_means(sums)
        return period_frame(mat.items, origin_d, protection_period, mean, q, levels)
