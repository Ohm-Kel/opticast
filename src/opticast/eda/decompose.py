"""MSTL decomposition of the store-level daily total (statsforecast).

MSTL (Bandara, Hyndman and Bergmeir, 2021) extends STL to several seasonal periods by
estimating them iteratively. Daily retail sales have a weekly cycle (7) and an annual
cycle (365), so a single-period STL would push one cycle into the remainder.

A period is used only if the series holds at least two full cycles of it; otherwise the
seasonal estimate is unidentifiable. The decomposition is descriptive (EDA), run on the
store total because item-level series are mostly zeros.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def usable_periods(n_obs: int, periods: Sequence[int]) -> list[int]:
    """Periods with at least two full cycles in ``n_obs`` observations, ascending."""
    return sorted(p for p in periods if p > 1 and n_obs >= 2 * p)


def mstl_decompose(values: np.ndarray, periods: Sequence[int]) -> pd.DataFrame:
    """Return columns ``data``, ``trend``, one ``seasonal_<p>`` per period, ``remainder``.

    Raises ``ValueError`` when the series is too short for any requested period.
    """
    # statsforecast is imported lazily: it compiles numba code on first import.
    from statsforecast.models import MSTL  # noqa: PLC0415

    series = np.asarray(values, dtype=float)
    chosen = usable_periods(len(series), periods)
    if not chosen:
        raise ValueError(f"Series of length {len(series)} is too short for periods {periods}.")
    model = MSTL(season_length=chosen).fit(y=series)
    raw: pd.DataFrame = model.model_
    seasonal_cols = [c for c in raw.columns if c.startswith("seasonal")]
    result = pd.DataFrame({"data": raw["data"].to_numpy(), "trend": raw["trend"].to_numpy()})
    for period, column in zip(chosen, seasonal_cols, strict=True):
        result[f"seasonal_{period}"] = raw[column].to_numpy()
    result["remainder"] = raw["remainder"].to_numpy()
    return result


def variance_shares(decomposition: pd.DataFrame) -> dict[str, float]:
    """Share of the detrended variance explained by each seasonal component.

    Computed as Var(component) / Var(data - trend); shares need not sum to 1 because the
    components are not exactly orthogonal.
    """
    detrended = decomposition["data"] - decomposition["trend"]
    total = float(detrended.var())
    if total == 0.0:
        return {}
    return {
        column: float(decomposition[column].var()) / total
        for column in decomposition.columns
        if column.startswith("seasonal_") or column == "remainder"
    }
