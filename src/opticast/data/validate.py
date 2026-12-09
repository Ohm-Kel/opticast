"""Data-quality checks on the processed long sales table.

Checks are pure pandas so they run anywhere (CI, notebooks, the API) without DuckDB.
Hard checks raise; soft checks (warnings) are reported in the manifest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd

from opticast.data.schema import KEY_COLUMNS, SALES_COLUMNS


class DataValidationError(ValueError):
    """Raised when a hard data-quality check fails."""


@dataclass
class CheckResult:
    """Outcome of one named check."""

    name: str
    passed: bool
    detail: str = ""


@dataclass
class ValidationReport:
    """All check outcomes plus summary statistics written to the manifest."""

    checks: list[CheckResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, float | int | str] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def failures(self) -> list[CheckResult]:
        return [check for check in self.checks if not check.passed]

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.checks.append(CheckResult(name=name, passed=passed, detail=detail))

    def raise_if_failed(self) -> None:
        if not self.passed:
            lines = [f"- {c.name}: {c.detail}" for c in self.failures()]
            raise DataValidationError("Data validation failed:\n" + "\n".join(lines))


def validate_sales(
    df: pd.DataFrame,
    *,
    store_id: str,
    cat_id: str,
    first_date: date,
    last_date: date,
) -> ValidationReport:
    """Run every check on the processed sales table and return a report (does not raise).

    The table must hold one row per (item, day) from each item's first sale to ``last_date``.
    """
    report = ValidationReport()

    missing = [c for c in SALES_COLUMNS if c not in df.columns]
    report.add("columns_present", not missing, f"missing: {missing}" if missing else "")
    if missing:
        return report

    report.add("not_empty", len(df) > 0, f"{len(df)} rows")
    if df.empty:
        return report

    dates = pd.to_datetime(df["date"]).dt.date

    duplicated = int(df.duplicated(list(KEY_COLUMNS)).sum())
    report.add("unique_item_day", duplicated == 0, f"{duplicated} duplicate (item, day) rows")

    null_keys = int(df[["item_id", "d_num", "date", "sales"]].isna().sum().sum())
    report.add("no_null_keys_or_sales", null_keys == 0, f"{null_keys} nulls")

    non_integer = int((df["sales"] % 1 != 0).sum())
    negative = int((df["sales"] < 0).sum())
    report.add(
        "sales_non_negative_integer",
        negative == 0 and non_integer == 0,
        f"{negative} negative, {non_integer} non-integer",
    )

    expected_dates = df["d_num"].map(lambda d: first_date + timedelta(days=int(d) - 1))
    mismatched = int((expected_dates != dates).sum())
    report.add("d_num_matches_date", mismatched == 0, f"{mismatched} rows disagree")

    min_date, max_date = min(dates), max(dates)
    report.add(
        "date_range",
        min_date >= first_date and max_date == last_date,
        f"observed {min_date} to {max_date}, expected within {first_date} to {last_date}",
    )

    scope_ok = set(df["store_id"].unique()) == {store_id} and set(df["cat_id"].unique()) == {cat_id}
    report.add(
        "scope",
        scope_ok,
        f"stores {sorted(df['store_id'].unique())}, " f"categories {sorted(df['cat_id'].unique())}",
    )

    per_item = df.groupby("item_id")["d_num"].agg(["min", "max", "count"])
    gaps = per_item[(per_item["max"] - per_item["min"] + 1) != per_item["count"]]
    report.add("no_gaps_after_first_sale", gaps.empty, f"{len(gaps)} items with gaps")

    not_to_end = per_item[per_item["max"] != (last_date - first_date).days + 1]
    report.add(
        "every_item_reaches_last_day", not_to_end.empty, f"{len(not_to_end)} items stop early"
    )

    first_rows = df.loc[df.groupby("item_id")["d_num"].idxmin()]
    zero_first = int((first_rows["sales"] <= 0).sum())
    report.add(
        "series_start_at_first_sale", zero_first == 0, f"{zero_first} items start with a zero"
    )

    null_price_share = float(df["sell_price"].isna().mean())
    if null_price_share > 0:
        report.warnings.append(
            f"{null_price_share:.4%} of rows have no sell price after the first sale"
        )

    report.stats.update(
        rows=len(df),
        items=int(df["item_id"].nunique()),
        first_date=str(min_date),
        last_date=str(max_date),
        zero_share=float((df["sales"] == 0).mean()),
        null_price_share=null_price_share,
    )
    return report
