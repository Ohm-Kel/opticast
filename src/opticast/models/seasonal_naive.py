"""Seasonal Naive with empirical residual quantiles (daily product only).

Point: the value on the same weekday of the most recent observed week,
    yhat(origin + h) = y(origin + h - 7k),  k = ceil(h / 7).
Uncertainty: for each k, residuals e_t = y_t - y_{t-7k} over the trailing window;
    q_tau(origin + h) = max(0, yhat + Q_tau(e^(k))).
Seasonal Naive is an accuracy benchmark only; the spec does not use it for ordering.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from opticast.models.base import daily_frame, history_matrix, row_quantiles


class SeasonalNaive:
    """Weekly seasonal naive forecaster."""

    name = "seasonal_naive"
    has_period_product = False  # accuracy benchmark only; not used for ordering

    def __init__(self, window: int = 365, season: int = 7) -> None:
        self.window = window
        self.season = season

    @property
    def cache_config(self) -> dict[str, object]:
        return {"window": self.window, "season": self.season}

    def forecast_daily(
        self, history: pd.DataFrame, origin_d: int, horizon: int, levels: Sequence[float]
    ) -> pd.DataFrame:
        max_k = math.ceil(horizon / self.season)
        span = self.window + self.season * max_k
        mat = history_matrix(history, origin_d, window=span)
        values = mat.values
        n_items = values.shape[0]
        point = np.zeros((n_items, horizon))
        quant = np.zeros((n_items, horizon, len(levels)))
        resid_q: dict[int, np.ndarray] = {}
        for k in range(1, max_k + 1):
            lag = self.season * k
            # e_t = y_t - y_{t-lag}, aligned on t; shorter histories simply give fewer residuals.
            residuals = (values[:, lag:] - values[:, :-lag])[:, -self.window :]
            resid_q[k] = row_quantiles(residuals, levels)
        for h in range(1, horizon + 1):
            k = math.ceil(h / self.season)
            col = mat.column(origin_d + h - self.season * k)
            point[:, h - 1] = np.nan_to_num(values[:, col], nan=0.0)
            quant[:, h - 1, :] = point[:, h - 1, None] + resid_q[k]
        return daily_frame(mat.items, origin_d, horizon, point, quant, levels)

    def forecast_period(
        self, history: pd.DataFrame, origin_d: int, protection_period: int, levels: Sequence[float]
    ) -> pd.DataFrame | None:
        return None
