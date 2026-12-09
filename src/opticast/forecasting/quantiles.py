"""Quantile helpers: naming, crossing repair, non-negativity, interpolation, inverse ECDF.

From a target level tau* to an order-up-to level S (docs/SPEC.md):
1. grid models: sort the grid (crossing repair), interpolate linearly in tau between the two
   grid levels that bracket tau*;
2. tau* outside the grid is clamped to the nearest grid level and flagged; never extrapolated;
3. sample models: smallest integer s with ECDF(s) >= tau*, no interpolation;
4. round up to a whole unit and clip at zero in every case.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


def qcol(level: float) -> str:
    """Column name for a quantile level, e.g. 0.05 -> 'q0.050'."""
    return f"q{level:.3f}"


def quantile_columns(levels: Sequence[float]) -> list[str]:
    return [qcol(level) for level in levels]


def sort_and_clip(frame: pd.DataFrame, levels: Sequence[float]) -> pd.DataFrame:
    """Make quantile columns non-decreasing in level and non-negative, in place-safe copy.

    Sorting each row (monotone rearrangement) fixes quantile crossing; clipping at zero holds
    because demand cannot be negative (CLAUDE.md: clip every forecast at zero).
    """
    cols = quantile_columns(sorted(levels))
    out = frame.copy()
    values = np.sort(out[cols].to_numpy(dtype=float), axis=1)
    out[cols] = np.clip(values, 0.0, None)
    if "point" in out.columns:
        out["point"] = out["point"].clip(lower=0.0)
    return out


def empirical_quantiles(samples: np.ndarray, levels: Sequence[float]) -> np.ndarray:
    """Inverse empirical CDF: smallest sample value s with ECDF(s) >= level.

    For discrete demand this is the newsvendor-style choice: no interpolation between
    observed values, so a quantile is always an attainable count.
    """
    data = np.asarray(samples, dtype=float)
    if data.size == 0:
        return np.full(len(levels), np.nan)
    return np.quantile(data, list(levels), method="inverted_cdf")


@dataclass(frozen=True)
class LevelResult:
    """Values at one target level for every row, and whether tau* had to be clamped."""

    values: np.ndarray
    clamped: bool
    tau_used: float


def interpolate_level(grid: np.ndarray, levels: Sequence[float], tau: float) -> LevelResult:
    """Linear interpolation in tau across a quantile grid (rows x levels), after sorting.

    tau outside [min(levels), max(levels)] is clamped to the nearest end and flagged; the grid
    is never extrapolated, because the tails beyond it are where models are least reliable.
    """
    lv = np.asarray(levels, dtype=float)
    if lv.ndim != 1 or len(lv) < 2 or np.any(np.diff(lv) <= 0):
        raise ValueError("levels must be strictly increasing with at least two values")
    values = np.sort(np.atleast_2d(np.asarray(grid, dtype=float)), axis=1)
    if values.shape[1] != len(lv):
        raise ValueError(f"grid has {values.shape[1]} columns for {len(lv)} levels")
    used = float(np.clip(tau, lv[0], lv[-1]))
    clamped = not np.isclose(used, tau)
    j = int(np.clip(np.searchsorted(lv, used, side="right") - 1, 0, len(lv) - 2))
    weight = (used - lv[j]) / (lv[j + 1] - lv[j])
    result = values[:, j] + weight * (values[:, j + 1] - values[:, j])
    return LevelResult(np.clip(result, 0.0, None), clamped, used)


def order_up_to(grid: np.ndarray, levels: Sequence[float], tau: float) -> LevelResult:
    """Integer order-up-to levels: interpolated quantile rounded up, never below zero.

    Rounding up gives the smallest whole quantity whose (interpolated) CDF reaches tau*, the
    newsvendor-style choice for discrete demand. A tiny tolerance stops float noise such as
    3.0000000001 from adding a unit.
    """
    raw = interpolate_level(grid, levels, tau)
    values = np.ceil(raw.values - 1e-9).clip(min=0.0)
    return LevelResult(values, raw.clamped, raw.tau_used)


def sample_order_up_to(samples: np.ndarray, tau: float) -> float:
    """Smallest integer s with ECDF(s) >= tau for sample-based models; 0 if no samples."""
    data = np.asarray(samples, dtype=float)
    data = data[~np.isnan(data)]
    if data.size == 0:
        return 0.0
    if not 0.0 < tau <= 1.0:
        raise ValueError(f"tau must be in (0, 1], got {tau}")
    value = float(np.quantile(data, tau, method="inverted_cdf"))
    return max(0.0, float(np.ceil(value - 1e-9)))
