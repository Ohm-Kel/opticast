"""Row order of validation tables: F1, F2, F3, then the mean, within each model."""

import pandas as pd

from opticast.backtest.stage import MEAN_LABEL, with_fold_mean


def test_mean_row_comes_after_every_fold() -> None:
    frame = pd.DataFrame(
        {
            "model": ["b", "a", "a", "a", "b", "b"],
            "fold": ["F2", "F3", "F1", "F2", "F1", "F3"],
            "wrmsse": [2.0, 3.0, 1.0, 2.0, 1.0, 3.0],
        }
    )
    table = with_fold_mean(frame, ["wrmsse"])
    assert table["model"].tolist() == ["a"] * 4 + ["b"] * 4
    assert table["fold"].tolist() == ["F1", "F2", "F3", MEAN_LABEL] * 2
    assert table.loc[table["fold"] == MEAN_LABEL, "wrmsse"].tolist() == [2.0, 2.0]
