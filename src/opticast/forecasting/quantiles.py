"""Quantile helpers: column naming, crossing repair, non-negativity, inverse empirical CDF.

Interpolation to an arbitrary target level (for order-up-to levels) arrives on Day 5.
"""

from __future__ import annotations

from collections.abc import Sequence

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
