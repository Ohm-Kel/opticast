"""Rolling split-conformal adjustment of quantile forecasts, one quantile level at a time.

For a level tau and a calibration set of past forecasts with realised values, the score of a
row is the scaled miss  r = (y - q_tau) / scale_item,  where scale_item is the item's mean
absolute one-step naive change (the same scale as the scaled pinball loss). Scaling makes one
offset usable for slow and fast items alike. The adjusted quantile is

    q~_tau = max(0, q_tau + delta_tau * scale_item),   delta_tau = r_(k),  k = ceil((n + 1) tau),

the k-th smallest score (the split-conformal quantile). If the calibration rows were
exchangeable with the new ones, P(y <= q~_tau) >= tau would hold. Daily sales are not
exchangeable (trend, seasonality, overlapping P-day windows), so OptiCast reports the
coverage it actually gets and claims no finite-sample guarantee (docs/SPEC.md).

Applying this to both ends of a central interval, at alpha/2 and 1 - alpha/2, is the
one-sided form of conformalised quantile regression (Romano, Patterson and Candes, 2019).

Which periods may calibrate which fold is fixed in ``configs/backtest.yaml``
(``calibration.sources``): only periods that end before the fold's cutoff.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from opticast.forecasting.quantiles import qcol, sort_and_clip


def _scale_of(frame: pd.DataFrame, scales: pd.DataFrame) -> np.ndarray:
    """Per-row item scale; 0 where the item has no usable scale (it is then never shifted)."""
    lookup = scales.set_index("item_id")["mae_scale"]
    values = frame["item_id"].map(lookup).to_numpy(dtype=float)
    return np.where(np.isfinite(values) & (values > 0), values, 0.0)


def conformal_quantile(scores: np.ndarray, tau: float) -> float:
    """k-th smallest score with k = ceil((n + 1) tau), capped at the largest score."""
    data = np.sort(np.asarray(scores, dtype=float)[np.isfinite(scores)])
    if data.size == 0:
        return 0.0
    k = int(np.ceil((data.size + 1) * tau))
    return float(data[min(max(k, 1), data.size) - 1])


def conformal_offsets(
    calibration: pd.DataFrame, levels: Sequence[float], scales: pd.DataFrame
) -> dict[float, float]:
    """Offset delta_tau per level, in units of the item scale, from realised past forecasts."""
    scale = _scale_of(calibration, scales)
    usable = scale > 0
    y = calibration["y"].to_numpy(dtype=float)
    offsets: dict[float, float] = {}
    for level in levels:
        q = calibration[qcol(level)].to_numpy(dtype=float)
        scores = (y[usable] - q[usable]) / scale[usable]
        offsets[float(level)] = conformal_quantile(scores, float(level))
    return offsets


def apply_offsets(
    frame: pd.DataFrame,
    levels: Sequence[float],
    offsets: Mapping[float, float],
    scales: pd.DataFrame,
) -> pd.DataFrame:
    """Shift each quantile column by offset x item scale, then repair crossing and clip at 0."""
    scale = _scale_of(frame, scales)
    out = frame.copy()
    for level in levels:
        column = qcol(level)
        out[column] = out[column].to_numpy(dtype=float) + offsets[float(level)] * scale
    return sort_and_clip(out, levels)


def needs_conformal(
    observed: Mapping[float, float], check_levels: Sequence[float], trigger: float
) -> bool:
    """True when observed coverage misses any checked nominal level by more than ``trigger``.

    ``observed`` maps a nominal level (0.8 for an 80% interval, or tau for a one-sided
    quantile) to its raw F1-F3 mean coverage.
    """
    missing = [lv for lv in check_levels if lv not in observed]
    if missing:
        raise KeyError(f"no observed coverage for levels {missing}")
    return any(abs(observed[lv] - lv) > trigger for lv in check_levels)
