"""Shared model interface and a dense item-by-day history matrix.

Every model receives ``history`` holding only days <= origin and raises if it sees a later
day, so no model can peek past its forecast origin by construction.

Outputs are wide frames:
    daily:  item_id, origin_d, target_d, horizon, point, q0.050 ... q0.950
    period: item_id, origin_d, P, point, q0.500 ... q0.990
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from opticast.forecasting.quantiles import quantile_columns, sort_and_clip


class LookAheadError(ValueError):
    """Raised when a model is handed data after its forecast origin."""


class Forecaster(Protocol):
    """Interface every model implements."""

    @property
    def name(self) -> str: ...

    def forecast_daily(
        self, history: pd.DataFrame, origin_d: int, horizon: int, levels: Sequence[float]
    ) -> pd.DataFrame: ...

    def forecast_period(
        self, history: pd.DataFrame, origin_d: int, protection_period: int, levels: Sequence[float]
    ) -> pd.DataFrame | None: ...


def check_no_lookahead(history: pd.DataFrame, origin_d: int) -> None:
    """Raise ``LookAheadError`` if ``history`` contains any day after ``origin_d``."""
    latest = int(history["d_num"].max())
    if latest > origin_d:
        raise LookAheadError(f"history reaches d_{latest}, after origin d_{origin_d}")


@dataclass(frozen=True)
class HistoryMatrix:
    """Sales as items x days ending at ``origin_d``; NaN before an item's first sale."""

    items: np.ndarray
    values: np.ndarray
    first_d: int
    origin_d: int

    def column(self, d_num: int) -> int:
        return d_num - self.first_d


def history_matrix(
    history: pd.DataFrame,
    origin_d: int,
    window: int | None = None,
    items: Sequence[str] | None = None,
) -> HistoryMatrix:
    """Pivot the last ``window`` days up to ``origin_d`` (all days if None)."""
    check_no_lookahead(history, origin_d)
    first_d = 1 if window is None else max(1, origin_d - window + 1)
    frame = history[history["d_num"].between(first_d, origin_d)]
    item_index = pd.Index(sorted(items if items is not None else history["item_id"].unique()))
    wide = frame.pivot(index="item_id", columns="d_num", values="sales")
    wide = wide.reindex(index=item_index, columns=range(first_d, origin_d + 1))
    return HistoryMatrix(
        items=item_index.to_numpy(),
        values=wide.to_numpy(dtype=float),
        first_d=first_d,
        origin_d=origin_d,
    )


def row_quantiles(values: np.ndarray, levels: Sequence[float]) -> np.ndarray:
    """Per-row inverse-ECDF quantiles ignoring NaN; rows with no data give 0. Shape (rows, L)."""
    out = np.zeros((values.shape[0], len(levels)))
    has_data = ~np.isnan(values).all(axis=1)
    if has_data.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q = np.nanquantile(values[has_data], list(levels), axis=1, method="inverted_cdf")
        out[has_data] = q.T
    return out


def row_means(values: np.ndarray) -> np.ndarray:
    """Per-row mean ignoring NaN; rows with no data give 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nan_to_num(np.nanmean(values, axis=1), nan=0.0)


def rolling_sums(values: np.ndarray, width: int) -> np.ndarray:
    """Sums over every complete window of ``width`` columns; NaN where any value is missing.

    Column j of the result covers input columns j .. j + width - 1.
    """
    filled = np.nan_to_num(values, nan=0.0)
    observed = (~np.isnan(values)).astype(float)
    csum = np.concatenate([np.zeros((values.shape[0], 1)), np.cumsum(filled, axis=1)], axis=1)
    ccount = np.concatenate([np.zeros((values.shape[0], 1)), np.cumsum(observed, axis=1)], axis=1)
    sums = csum[:, width:] - csum[:, :-width]
    counts = ccount[:, width:] - ccount[:, :-width]
    return np.where(counts == width, sums, np.nan)


def daily_frame(
    items: np.ndarray,
    origin_d: int,
    horizon: int,
    point: np.ndarray,
    quantiles: np.ndarray,
    levels: Sequence[float],
) -> pd.DataFrame:
    """Assemble a wide daily forecast frame from arrays shaped (items, horizon[, levels])."""
    n_items = len(items)
    frame = pd.DataFrame(
        {
            "item_id": np.repeat(items, horizon),
            "origin_d": origin_d,
            "target_d": np.tile(np.arange(origin_d + 1, origin_d + horizon + 1), n_items),
            "horizon": np.tile(np.arange(1, horizon + 1), n_items),
            "point": point.reshape(-1),
        }
    )
    for j, column in enumerate(quantile_columns(levels)):
        frame[column] = quantiles[:, :, j].reshape(-1)
    return sort_and_clip(frame, levels)


def period_frame(
    items: np.ndarray,
    origin_d: int,
    protection_period: int,
    point: np.ndarray,
    quantiles: np.ndarray,
    levels: Sequence[float],
) -> pd.DataFrame:
    """Assemble a wide P-day forecast frame from arrays shaped (items,) and (items, levels)."""
    frame = pd.DataFrame(
        {"item_id": items, "origin_d": origin_d, "P": protection_period, "point": point}
    )
    for j, column in enumerate(quantile_columns(levels)):
        frame[column] = quantiles[:, j]
    return sort_and_clip(frame, levels)
