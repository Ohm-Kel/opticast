"""Croston's method with the Syntetos-Boylan Approximation (SBA), fixed alpha = 0.1.

Croston separates intermittent demand into the size of non-zero demands z and the interval
between them p, smoothing each with simple exponential smoothing, updated only on demand days:

    on a day with demand y > 0 after q days since the last demand:
        z <- z + alpha * (y - z)
        p <- p + alpha * (q - p)
    forecast of the daily rate:  f = (1 - alpha / 2) * z / p      (SBA bias correction)

Initialisation at the first sale (where every series starts): z = y_first, p = 1.
alpha is fixed at 0.1 and never tuned (CLAUDE.md), so the baseline has no parameter that
could be fitted to validation data.

Uncertainty (no closed form exists for SBA): empirical quantiles of its own one-step-ahead
errors over the trailing window, and for P-day totals, of the errors of P x rate against the
realised P-day sums, using only origins whose targets end on or before the forecast origin.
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
    row_quantiles,
)


def sba_filter(values: np.ndarray, alpha: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Run SBA over a (items x days) matrix with NaN before each item's first sale.

    Returns ``(fitted, final)``: ``fitted[:, t]`` is the rate forecast for day t made at the end
    of day t - 1 (NaN until the first demand has been seen), and ``final`` is the rate forecast
    for the day after the last column.
    """
    n_items, n_days = values.shape
    size = np.full(n_items, np.nan)
    interval = np.full(n_items, np.nan)
    since = np.zeros(n_items)
    fitted = np.full((n_items, n_days), np.nan)
    correction = 1.0 - alpha / 2.0
    for t in range(n_days):
        fitted[:, t] = correction * size / interval
        y = values[:, t]
        active = ~np.isnan(y)
        since[active] += 1.0
        demand = active & (y > 0)
        first = demand & np.isnan(size)
        size[first] = y[first]
        interval[first] = 1.0
        update = demand & ~first
        size[update] += alpha * (y[update] - size[update])
        interval[update] += alpha * (since[update] - interval[update])
        since[demand] = 0.0
    final = correction * size / interval
    return fitted, np.nan_to_num(final, nan=0.0)


class CrostonSBA:
    """SBA rate forecast with empirical error quantiles."""

    name = "croston_sba"

    def __init__(self, alpha: float = 0.1, window: int = 365) -> None:
        self.alpha = alpha
        self.window = window

    def _filter(
        self, history: pd.DataFrame, origin_d: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mat = history_matrix(history, origin_d)  # full history: SBA state needs every day
        fitted, final = sba_filter(mat.values, self.alpha)
        return mat.items, mat.values[:, -self.window :], fitted[:, -self.window :], final

    @property
    def cache_config(self) -> dict[str, object]:
        return {"alpha": self.alpha, "window": self.window}

    def forecast_daily(
        self, history: pd.DataFrame, origin_d: int, horizon: int, levels: Sequence[float]
    ) -> pd.DataFrame:
        items, actual, fitted, rate = self._filter(history, origin_d)
        errors = row_quantiles(actual - fitted, levels)
        point = np.repeat(rate[:, None], horizon, axis=1)
        quant = point[:, :, None] + errors[:, None, :]
        return daily_frame(items, origin_d, horizon, point, quant, levels)

    def forecast_period(
        self, history: pd.DataFrame, origin_d: int, protection_period: int, levels: Sequence[float]
    ) -> pd.DataFrame:
        p = protection_period
        items, actual, fitted, rate = self._filter(history, origin_d)
        # Realised P-day sums starting the day after each in-window origin s: columns s+1..s+P.
        realised = rolling_sums(actual, p)[:, 1:]
        # Rate forecast made at origin s is fitted[:, s + 1] (the forecast for day s+1).
        made_at = fitted[:, 1 : 1 + realised.shape[1]]
        errors = row_quantiles(realised - p * made_at, levels)
        point = p * rate
        return period_frame(items, origin_d, p, point, point[:, None] + errors, levels)
