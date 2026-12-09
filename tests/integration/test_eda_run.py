"""End-to-end EDA on synthetic data (needs DuckDB, pyarrow and statsforecast)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from opticast.config import (
    BacktestConfig,
    DataConfig,
    load_backtest_config,
    load_data_config,
    load_eda_config,
)
from opticast.data.synthetic import SyntheticSpec, synthetic_config, write_raw_files

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")
pytest.importorskip("statsforecast")

from opticast.data.ingest import run_ingest
from opticast.eda.run import run_eda

pytestmark = pytest.mark.eda
EDA_MAX_D = 760  # > 2 x 365 so the annual period is used


@pytest.fixture
def built(tmp_path: Path, repo_root: Path) -> tuple[DataConfig, BacktestConfig]:
    spec = SyntheticSpec(n_days=820, items_per_dept=4, seed=11)
    config = synthetic_config(load_data_config(repo_root), spec, tmp_path / "data")
    write_raw_files(spec, config.paths.raw_dir)
    run_ingest(config)
    backtest = replace(load_backtest_config(repo_root), eda_max_d=EDA_MAX_D)
    return config, backtest


def _run(built: tuple[DataConfig, BacktestConfig], out: Path, repo_root: Path):  # type: ignore[no-untyped-def]
    config, backtest = built
    return run_eda(
        config,
        backtest,
        load_eda_config(repo_root),
        output_dir=out,
        class_file=out / "demand_class.parquet",
    )


def test_eda_reads_only_up_to_boundary(built, tmp_path: Path, repo_root: Path) -> None:  # type: ignore[no-untyped-def]
    result = _run(built, tmp_path / "eda", repo_root)
    config, _ = built
    assert result.summary["last_date"] == str(config.date_of(EDA_MAX_D))
    audit = (config.paths.audit_dir / "loader_access.jsonl").read_text().splitlines()
    assert all(json.loads(line)["until_d"] <= EDA_MAX_D for line in audit)


def test_eda_writes_report_figures_and_classes(
    built, tmp_path: Path, repo_root: Path  # type: ignore[no-untyped-def]
) -> None:
    out = tmp_path / "eda"
    result = _run(built, out, repo_root)
    assert all(path.is_file() and path.stat().st_size > 0 for path in result.figure_files)
    report = result.report_file.read_text()
    assert "Demand classes" in report and "nan" not in report.lower()
    assert result.summary["decomposition"]["periods"] == [7, 365]
    classes = pd.read_parquet(out / "demand_class.parquet")
    assert set(classes["demand_class"]) <= {"smooth", "erratic", "intermittent", "lumpy"}
    assert sum(result.summary["class_counts"].values()) == result.summary["items"]
    assert {r["rule"] for r in result.summary["zero_runs"]["comparison"]} == {
        "global",
        "poisson",
        "occurrence",
    }


def test_item_level_outputs_stay_local(
    built, tmp_path: Path, repo_root: Path  # type: ignore[no-untyped-def]
) -> None:
    config, _ = built
    out = tmp_path / "eda"
    result = _run(built, out, repo_root)
    assert "FOODS_" not in result.report_file.read_text()  # no item ids in the public report
    local = config.paths.processed_dir / "eda_local"
    assert (local / "zero_run_examples.csv").is_file()
    assert not list(out.rglob("zero_run_examples*"))


def test_figures_are_byte_identical_on_rerun(
    built, tmp_path: Path, repo_root: Path  # type: ignore[no-untyped-def]
) -> None:
    first = _run(built, tmp_path / "a", repo_root)
    second = _run(built, tmp_path / "b", repo_root)
    for a, b in zip(first.figure_files, second.figure_files, strict=True):
        assert hashlib.sha256(a.read_bytes()).digest() == hashlib.sha256(b.read_bytes()).digest()
