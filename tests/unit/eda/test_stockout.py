from __future__ import annotations

import math

import pandas as pd
import pytest

from opticast.eda.stockout import flag_stockout_runs, run_length_threshold, zero_rates


@pytest.mark.parametrize(("p0", "k"), [(0.05, 2), (0.5, 7), (0.8, 21), (0.0, 1)])
def test_threshold_is_smallest_run_below_probability(p0: float, k: float) -> None:
    assert run_length_threshold(p0, 0.01) == k
    if 0 < p0 < 1:
        assert p0**k < 0.01 <= p0 ** (k - 1)


def test_items_that_never_sell_are_never_flagged() -> None:
    assert run_length_threshold(1.0, 0.01) == math.inf


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1])
def test_threshold_probability_validated(bad: float) -> None:
    with pytest.raises(ValueError):
        run_length_threshold(0.5, bad)


def _frame(values: list[int], item: str = "A") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": item,
            "d_num": range(1, len(values) + 1),
            "wm_yr_wk": [11101 + i // 7 for i in range(len(values))],
            "sales": values,
        }
    )


def test_long_run_flagged_short_run_not() -> None:
    # Training window: 20 days, 1 zero -> p0 = 0.05 -> k = 2.
    train = [3] * 9 + [0] + [3] * 10
    later = [3, 0, 3, 0, 0, 3]  # a single zero (not flagged), then a run of two (flagged)
    flagged = flag_stockout_runs(_frame(train + later), cutoff_d=20, threshold=0.01)
    tail = flagged.tail(6)
    assert tail["possible_stockout"].tolist() == [False, False, False, True, True, False]


def test_p0_uses_training_window_only() -> None:
    values = [3] * 10 + [0] * 10
    assert zero_rates(_frame(values), cutoff_d=10).loc["A"] == 0.0


def test_rows_are_masked_never_deleted() -> None:
    frame = pd.concat([_frame([3, 0, 0, 0, 3, 3, 3]), _frame([1, 1, 0, 1, 1, 1, 1], "B")])
    flagged = flag_stockout_runs(frame, cutoff_d=7, threshold=0.01)
    assert len(flagged) == len(frame)
    assert flagged.groupby("item_id")["d_num"].apply(list).tolist() == [list(range(1, 8))] * 2


def test_week_mask_covers_whole_week() -> None:
    values = [2] * 13 + [0]  # zero on day 14, in week 2; p0 on first 13 days = 0 -> k = 1
    flagged = flag_stockout_runs(_frame(values), cutoff_d=13, threshold=0.01)
    week2 = flagged[flagged["wm_yr_wk"] == 11102]
    assert week2["stockout_week_mask"].all()
    assert not flagged[flagged["wm_yr_wk"] == 11101]["stockout_week_mask"].any()
