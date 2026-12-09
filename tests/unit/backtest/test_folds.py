from __future__ import annotations

from pathlib import Path

import pytest

from opticast.backtest.folds import review_origins, scored_origins
from opticast.config import load_backtest_config


def test_review_origins_are_weekly_from_cutoff(repo_root: Path) -> None:
    f1 = load_backtest_config(repo_root).folds[0]
    assert review_origins(f1) == [1829, 1836, 1843, 1850]


@pytest.mark.parametrize(("p", "expected"), [(7, 4), (8, 3), (10, 3), (14, 3)])
def test_targets_must_stay_inside_the_window(repo_root: Path, p: int, expected: int) -> None:
    for fold in load_backtest_config(repo_root).folds:
        origins = scored_origins(fold, p)
        assert len(origins) == expected
        assert all(t + p <= fold.window_end_d for t in origins)


def test_f3_targets_never_reach_the_test_fold(repo_root: Path) -> None:
    config = load_backtest_config(repo_root)
    f3 = next(f for f in config.folds if f.name == "F3")
    for p in (8, 10, 14):
        assert max(t + p for t in scored_origins(f3, p)) <= config.last_non_test_d


def test_invalid_period_rejected(repo_root: Path) -> None:
    with pytest.raises(ValueError):
        scored_origins(load_backtest_config(repo_root).folds[0], 0)
