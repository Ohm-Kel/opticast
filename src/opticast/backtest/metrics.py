"""Forecast accuracy and calibration metrics.

Point accuracy (M5 conventions, item level):
    RMSSE_i = sqrt( mean_h (y - yhat)^2 / mean_t (y_t - y_{t-1})^2 )
    The scale is the in-sample one-step naive MSE on item i's training history, so items of
    different volume are comparable. Items with a zero scale (constant history) are excluded.
    WRMSSE = sum_i w_i RMSSE_i, with w_i = item i's dollar sales over the last 28 training days,
    normalised to sum to 1 over the items that have a valid RMSSE.

Quantile accuracy:
    pinball_tau(y, q) = tau * (y - q) if y >= q else (1 - tau) * (q - y)
    Scaled pinball (M5 uncertainty track): average pinball over levels divided by the
    in-sample mean absolute one-step naive error.

Calibration:
    Interval coverage uses inclusive bounds [lo, hi]. With count data many intervals are
    degenerate (lo == hi, usually 0), which counts every zero day as covered; their share is
    reported, and coverage on non-degenerate intervals separately.
    Randomised PIT for discrete forecasts: u = F(y - 1) + v * (F(y) - F(y - 1)), v ~ U(0, 1).
    The plain PIT F(y) is not uniform for counts even under perfect calibration
    (Czado, Gneiting and Held, 2009).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd


def naive_scales(history: pd.DataFrame) -> pd.DataFrame:
    """Per item: mean squared and mean absolute one-step naive differences of the history."""
    ordered = history.sort_values(["item_id", "d_num"])
    diff = ordered.groupby("item_id")["sales"].diff()
    frame = pd.DataFrame({"item_id": ordered["item_id"], "d2": diff**2, "d1": diff.abs()})
    scales = frame.groupby("item_id").agg(mse_scale=("d2", "mean"), mae_scale=("d1", "mean"))
    return scales.reset_index()


def revenue_weights(history: pd.DataFrame, *, last_d: int, days: int = 28) -> pd.Series:
    """Dollar sales per item over ``days`` days ending at ``last_d`` (unnormalised)."""
    window = history[history["d_num"].between(last_d - days + 1, last_d)]
    dollars = window["sales"] * window["sell_price"].fillna(0.0)
    return dollars.groupby(window["item_id"]).sum().rename("weight")


def pinball(y: np.ndarray, q: np.ndarray, level: float) -> np.ndarray:
    """Elementwise pinball (quantile) loss."""
    diff = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    return np.maximum(level * diff, (level - 1.0) * diff)


def point_metrics(
    frame: pd.DataFrame, scales: pd.DataFrame, weights: pd.Series
) -> dict[str, float]:
    """RMSSE (mean), WRMSSE, MAE and bias from rows with ``item_id``, ``y`` and ``point``."""
    err = frame["point"] - frame["y"]
    per_item = (err**2).groupby(frame["item_id"]).mean().rename("mse").to_frame()
    per_item = per_item.join(scales.set_index("item_id")["mse_scale"], how="left")
    valid = per_item[per_item["mse_scale"] > 0].copy()
    valid["rmsse"] = np.sqrt(valid["mse"] / valid["mse_scale"])
    w = weights.reindex(valid.index).fillna(0.0)
    wrmsse = float((valid["rmsse"] * w).sum() / w.sum()) if w.sum() > 0 else float("nan")
    return {
        "rmsse_mean": float(valid["rmsse"].mean()),
        "wrmsse": wrmsse,
        "mae": float(err.abs().mean()),
        "bias": float(err.mean()),
        "items_scored": float(len(valid)),
    }


def quantile_metrics(
    frame: pd.DataFrame, scales: pd.DataFrame, levels: Sequence[float], columns: Sequence[str]
) -> dict[str, float]:
    """Mean pinball loss and scaled pinball loss over all levels."""
    losses = np.column_stack(
        [
            pinball(frame["y"].to_numpy(), frame[c].to_numpy(), lv)
            for lv, c in zip(levels, columns, strict=True)
        ]
    )
    per_row = losses.mean(axis=1)
    per_item = pd.Series(per_row, index=frame.index).groupby(frame["item_id"]).mean()
    scale = scales.set_index("item_id")["mae_scale"].reindex(per_item.index)
    scaled = (per_item / scale)[scale > 0]
    return {"pinball_mean": float(per_row.mean()), "scaled_pinball": float(scaled.mean())}


def interval_metrics(
    frame: pd.DataFrame, lo_col: str, hi_col: str, nominal: float
) -> dict[str, float]:
    """Inclusive coverage, mean width, degenerate share and non-degenerate coverage."""
    y, lo, hi = frame["y"], frame[lo_col], frame[hi_col]
    covered = (y >= lo) & (y <= hi)
    degenerate = lo == hi
    key = f"{round(nominal * 100)}"
    out = {
        f"coverage_{key}": float(covered.mean()),
        f"width_{key}": float((hi - lo).mean()),
        f"degenerate_share_{key}": float(degenerate.mean()),
    }
    out[f"coverage_nondegenerate_{key}"] = (
        float(covered[~degenerate].mean()) if (~degenerate).any() else float("nan")
    )
    return out


def central_intervals(levels: Sequence[float]) -> list[tuple[float, float, float]]:
    """(nominal, lower level, upper level) for every symmetric pair in ``levels``."""
    rounded = {round(level, 6) for level in levels}
    pairs = []
    for lower in sorted(rounded):
        upper = round(1.0 - lower, 6)
        if lower < 0.5 and upper in rounded:
            pairs.append((round(upper - lower, 6), lower, upper))
    return sorted(pairs)


def randomised_pit(
    y: np.ndarray, cdf: Callable[[np.ndarray], np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    """Randomised PIT values for integer outcomes ``y`` under predictive CDFs ``cdf``.

    ``cdf(x)`` must return P(Y <= x) elementwise for the same rows as ``y``.
    """
    y_arr = np.asarray(y, dtype=float)
    upper = cdf(y_arr)
    lower = np.where(y_arr > 0, cdf(y_arr - 1.0), 0.0)
    return lower + rng.uniform(size=y_arr.shape) * (upper - lower)


def quantile_grid_cdf(
    values: np.ndarray, levels: Sequence[float]
) -> Callable[[np.ndarray], np.ndarray]:
    """Step CDF implied by a grid of quantiles (rows = observations, columns = levels).

    F(x) = largest level whose quantile is <= x (0 if none). Coarse with a 7-level grid, so
    PIT histograms from it are a diagnostic, not a test.
    """
    grid = np.asarray(values, dtype=float)
    lv = np.asarray(levels, dtype=float)

    def cdf(x: np.ndarray) -> np.ndarray:
        below = grid <= np.asarray(x, dtype=float)[:, None]
        return np.where(below.any(axis=1), (below * lv).max(axis=1), 0.0)

    return cdf
