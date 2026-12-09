"""Split-conformal offsets: order statistic, scaling, clipping and the switch-on rule."""

import numpy as np
import pandas as pd
import pytest

from opticast.calibration.conformal import (
    apply_offsets,
    conformal_offsets,
    conformal_quantile,
    needs_conformal,
)
from opticast.forecasting.quantiles import qcol

SCALES = pd.DataFrame({"item_id": ["a", "b", "z"], "mae_scale": [1.0, 2.0, 0.0]})


def test_conformal_quantile_is_the_ceil_n_plus_one_order_statistic() -> None:
    scores = np.arange(1.0, 10.0)  # n = 9
    assert conformal_quantile(scores, 0.5) == 5.0  # k = ceil(10 * 0.5) = 5
    assert conformal_quantile(scores, 0.9) == 9.0  # k = 9
    assert conformal_quantile(scores, 0.99) == 9.0  # k = 10 > n: capped at the maximum
    assert conformal_quantile(np.array([]), 0.9) == 0.0


def test_offsets_are_in_item_scale_units_and_skip_unscaled_items() -> None:
    calibration = pd.DataFrame(
        {
            "item_id": ["a", "a", "b", "b", "z"],
            "y": [3.0, 1.0, 6.0, 2.0, 100.0],
            qcol(0.5): [1.0, 1.0, 2.0, 2.0, 0.0],
        }
    )
    offsets = conformal_offsets(calibration, [0.5], SCALES)
    # scores: a -> 2, 0; b -> 2, 0; z excluded (scale 0). Sorted [0, 0, 2, 2], k = ceil(2.5) = 3
    assert offsets[0.5] == 2.0


def test_apply_offsets_shifts_by_scale_then_sorts_and_clips() -> None:
    frame = pd.DataFrame(
        {"item_id": ["a", "b", "z"], qcol(0.1): [1.0, 1.0, 5.0], qcol(0.9): [2.0, 2.0, 5.0]}
    )
    out = apply_offsets(frame, [0.1, 0.9], {0.1: -3.0, 0.9: 1.0}, SCALES)
    assert out[qcol(0.1)].tolist() == [0.0, 0.0, 5.0]  # clipped at 0; z unshifted
    assert out[qcol(0.9)].tolist() == [3.0, 4.0, 5.0]


def test_calibrated_quantile_reaches_nominal_coverage_on_exchangeable_data() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.poisson(5.0, size=2 * n).astype(float)
    frame = pd.DataFrame({"item_id": "a", "y": y, qcol(0.9): 4.0})  # far too low
    calibration, new = frame.iloc[:n], frame.iloc[n:]
    adjusted = apply_offsets(new, [0.9], conformal_offsets(calibration, [0.9], SCALES), SCALES)
    assert (new["y"] <= new[qcol(0.9)]).mean() < 0.6
    # Counts are discrete: coverage jumps to the next CDF step, so it lands at or just above
    # nominal (Poisson(5): P(Y <= 8) = 0.93), never meaningfully below it.
    assert 0.89 <= (adjusted["y"] <= adjusted[qcol(0.9)]).mean() <= 0.95


def test_switch_on_rule_uses_the_three_point_trigger() -> None:
    assert not needs_conformal({0.8: 0.82, 0.9: 0.88}, [0.8, 0.9], 0.03)
    assert needs_conformal({0.8: 0.872, 0.9: 0.937}, [0.8, 0.9], 0.03)
    assert needs_conformal({0.8: 0.80, 0.9: 0.86}, [0.8, 0.9], 0.03)
    with pytest.raises(KeyError):
        needs_conformal({0.8: 0.8}, [0.8, 0.9], 0.03)
