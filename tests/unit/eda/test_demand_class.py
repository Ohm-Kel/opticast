from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from opticast.eda.demand_class import classify, classify_items, demand_statistics


def _frame(series: dict[str, list[int]]) -> pd.DataFrame:
    rows = [
        (item, d + 1, value) for item, values in series.items() for d, value in enumerate(values)
    ]
    return pd.DataFrame(rows, columns=["item_id", "d_num", "sales"])


def test_adi_and_cv2_hand_computed() -> None:
    # 12 days, 4 non-zero days of sizes 2, 2, 2, 2 -> ADI = 12/4 = 3, CV2 = 0
    sales = _frame({"A": [2, 0, 0] * 4})
    stats = demand_statistics(sales, cutoff_d=12).loc["A"]
    assert stats["adi"] == pytest.approx(3.0)
    assert stats["cv2"] == pytest.approx(0.0)
    assert stats["zero_share"] == pytest.approx(2 / 3)


def test_cv2_uses_population_variance() -> None:
    # sizes 1 and 3: mean 2, population variance 1 -> CV2 = 1/4
    stats = demand_statistics(_frame({"A": [1, 3]}), cutoff_d=2).loc["A"]
    assert stats["cv2"] == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("adi", "cv2", "expected"),
    [
        (1.0, 0.1, "smooth"),
        (1.0, 0.9, "erratic"),
        (2.0, 0.1, "intermittent"),
        (2.0, 0.9, "lumpy"),
        (1.32, 0.1, "intermittent"),
        (1.0, 0.49, "erratic"),
    ],
)
def test_classification_regions_and_boundaries(adi: float, cv2: float, expected: str) -> None:
    stats = pd.DataFrame({"adi": [adi], "cv2": [cv2]}, index=["x"])
    assert classify(stats).loc["x"] == expected


def test_cutoff_excludes_later_days() -> None:
    # Before the cutoff the item sells every day; after it, it never sells.
    sales = _frame({"A": [5] * 10 + [0] * 30})
    stats = demand_statistics(sales, cutoff_d=10).loc["A"]
    assert stats["adi"] == pytest.approx(1.0)
    assert stats["n_days"] == 10


def test_items_without_history_are_new() -> None:
    sales = _frame({"A": [1, 1, 1, 1], "B": [0, 0, 0, 0]})
    sales.loc[sales["item_id"] == "B", "d_num"] += 10  # B launches after the cutoff
    result = classify_items(sales, cutoff_d=4).set_index("item_id")
    assert result.loc["B", "demand_class"] == "new"
    assert result.loc["A", "demand_class"] == "smooth"
    assert np.isnan(result.loc["B", "adi"])
