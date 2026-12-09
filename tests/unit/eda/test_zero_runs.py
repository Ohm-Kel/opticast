from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from opticast.eda.zero_runs import (
    ZeroRunRule,
    agreement_table,
    annotate_runs,
    compare_rules,
    flag_zero_runs,
    k_from_poisson_rate,
    k_from_zero_probability,
)


def _series(values: list[int], item: str = "A") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": item,
            "d_num": range(1, len(values) + 1),
            "wm_yr_wk": [11101 + i // 7 for i in range(len(values))],
            "sales": values,
        }
    )


DAILY = [2] * 28 + [0] * 10 + [2] * 3  # 2 units every day, then a 10-day gap
WEEKLY = [0, 0, 0, 0, 0, 0, 14] * 4 + [0] * 10 + [14]  # 14 units once a week, then a gap


def _run_k(values: list[int], rule: ZeroRunRule) -> float:
    flagged = flag_zero_runs(_series(values), rule, cutoff_d=len(values))
    return float(flagged.loc[flagged["d_num"] == 29, "k_threshold"].iloc[0])


def test_threshold_formulas_hand_computed() -> None:
    # Poisson: k > ln(100)/lambda = 4.605/2 = 2.30 -> 3
    assert k_from_poisson_rate(np.array([2.0]), 0.01)[0] == 3
    # Bernoulli zero probability 1/30: ln(0.01)/ln(1/30) = 1.35 -> 2
    assert k_from_zero_probability(np.array([1 / 30]), 0.01)[0] == 2
    assert k_from_zero_probability(np.array([0.0, 1.0]), 0.01).tolist() == [1, math.inf]
    assert k_from_poisson_rate(np.array([0.0]), 0.01)[0] == math.inf


def test_occurrence_separates_frequency_from_volume() -> None:
    # Both items average 2 units/day over the 28 days before the gap.
    poisson = ZeroRunRule("poisson", lookback=28)
    occurrence = ZeroRunRule("occurrence", lookback=28)
    assert _run_k(DAILY, poisson) == _run_k(WEEKLY, poisson) == 3
    # Daily seller: q = 29/30 -> k = 2.  Weekly seller: q = 5/30 -> p0 = 5/6 -> k = 26.
    assert _run_k(DAILY, occurrence) == 2
    assert _run_k(WEEKLY, occurrence) == 26


def test_parameters_use_only_days_before_the_run() -> None:
    rule = ZeroRunRule("occurrence", lookback=28)
    base = _run_k(DAILY + [5] * 20, rule)
    assert _run_k(DAILY + [0] * 20, rule) == base  # later days do not matter
    changed = list(DAILY)
    changed[4:24] = [0] * 20  # sale days inside the lookback window do: q = 9/30 -> k = 13
    assert _run_k(changed, rule) == 13 != base


def test_retrospective_flags_whole_run_prospective_from_kth_day() -> None:
    flagged = flag_zero_runs(_series(DAILY), ZeroRunRule("poisson", lookback=28), cutoff_d=41)
    run = flagged[flagged["d_num"].between(29, 38)]
    assert run["anomalous_zero_run"].all()
    assert run["anomalous_zero_run_prospective"].tolist() == [False, False] + [True] * 8


def test_runs_with_short_history_are_not_judged() -> None:
    values = [2] * 5 + [0] * 30
    flagged = flag_zero_runs(
        _series(values), ZeroRunRule("occurrence", min_history=14), cutoff_d=35
    )
    assert not flagged["anomalous_zero_run"].any()


def test_rows_masked_not_deleted_and_week_mask() -> None:
    frame = pd.concat([_series(DAILY), _series(WEEKLY, "B")])
    flagged = flag_zero_runs(frame, ZeroRunRule("poisson"), cutoff_d=41)
    assert len(flagged) == len(frame)
    weeks = flagged.groupby(["item_id", "wm_yr_wk"])
    assert (weeks["sensitivity_week_mask"].nunique() == 1).all()
    assert flagged["sensitivity_week_mask"].ge(flagged["anomalous_zero_run"]).all()


def test_global_rule_matches_reference_formula() -> None:
    train = [3] * 9 + [0] + [3] * 10  # p0 = 0.05 on the training window -> k = 2
    flagged = flag_zero_runs(_series([*train, 0, 0, 3]), ZeroRunRule("global"), cutoff_d=20)
    assert flagged.loc[flagged["d_num"] == 21, "k_threshold"].iloc[0] == 2
    assert flagged.loc[flagged["d_num"].isin([21, 22]), "anomalous_zero_run"].all()


@pytest.mark.parametrize(
    "kwargs",
    [{"name": "magic"}, {"name": "poisson", "alpha": 1.0}, {"name": "occurrence", "prior_a": 0.0}],
)
def test_invalid_rules_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ZeroRunRule(**kwargs)  # type: ignore[arg-type]


def test_comparison_is_monotone_in_alpha() -> None:
    rng = np.random.default_rng(3)
    frames = [
        _series(list(rng.poisson(rng.uniform(0.1, 3)) * (rng.random(200) > 0.4)), f"I{i}")
        for i in range(12)
    ]
    sales = pd.concat(frames, ignore_index=True)
    classes = pd.DataFrame(
        {"item_id": [f"I{i}" for i in range(12)], "demand_class": ["smooth", "lumpy"] * 6}
    )
    rules = [
        ZeroRunRule(n, alpha=a, lookback=28)
        for n in ("poisson", "occurrence")
        for a in (0.01, 0.001)
    ] + [ZeroRunRule("global", alpha=0.01)]
    table = compare_rules(sales, classes, rules, cutoff_d=200)
    assert table["flagged_day_share"].between(0, 1).all()
    assert (table["prospective_day_share"] <= table["flagged_day_share"]).all()
    for name in ("poisson", "occurrence"):
        loose, strict = table[table["rule"] == name].sort_values("alpha", ascending=False)[
            "flagged_day_share"
        ]
        assert strict <= loose
    assert {"share_smooth", "share_lumpy"} <= set(table.columns)


def test_agreement_table_lists_runs_and_flags() -> None:
    sales = pd.concat([_series(DAILY), _series(WEEKLY, "B")])
    rules = {"poisson": ZeroRunRule("poisson"), "occurrence": ZeroRunRule("occurrence")}
    runs = agreement_table(sales, rules, cutoff_d=41, min_length=10).set_index("item_id")
    assert bool(runs.loc["A", "flag_occurrence"]) and bool(runs.loc["A", "flag_poisson"])
    assert bool(runs.loc["B", "flag_poisson"]) and not bool(runs.loc["B", "flag_occurrence"])


def test_annotate_runs_positions() -> None:
    annotated = annotate_runs(_series([1, 0, 0, 0, 1]))
    assert annotated["pos_in_run"].tolist() == [0, 1, 2, 3, 0]
    assert annotated["run_length"].tolist() == [0, 3, 3, 3, 0]
