"""Forecast origins inside each fold.

Daily evaluation: one origin per fold, the training cutoff c, forecasting days c+1 .. c+28.

Protection-period (P-day) evaluation: weekly review origins inside the window,
t = c, c+7, c+14, c+21, each targeting days t+1 .. t+P. A target is scored only if it lies
entirely inside the fold's own window (t + P <= window end). This matters twice: the days must
be observed, and for F3 a target crossing d_1913 would reach into the test fold F4.
"""

from __future__ import annotations

from opticast.config import Fold

REVIEW_STEP = 7


def review_origins(fold: Fold, step: int = REVIEW_STEP) -> list[int]:
    """Weekly origins from the cutoff up to (excluding) the window's last day."""
    return list(range(fold.train_end_d, fold.window_end_d, step))


def scored_origins(fold: Fold, protection_period: int, step: int = REVIEW_STEP) -> list[int]:
    """Origins whose P-day target lies fully inside the fold window."""
    if protection_period < 1:
        raise ValueError(f"protection_period must be >= 1, got {protection_period}")
    return [t for t in review_origins(fold, step) if t + protection_period <= fold.window_end_d]
