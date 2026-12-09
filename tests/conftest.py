"""Shared fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from opticast.config import DataConfig, load_data_config
from opticast.data.synthetic import SyntheticSpec, synthetic_config, write_raw_files

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # make tests/helpers.py importable


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def spec() -> SyntheticSpec:
    return SyntheticSpec(n_days=120, items_per_dept=2, seed=7)


@pytest.fixture
def synthetic_dataset(tmp_path: Path, spec: SyntheticSpec, repo_root: Path) -> DataConfig:
    """Synthetic raw files on disk and a data config pointing at them."""
    config = synthetic_config(load_data_config(repo_root), spec, tmp_path / "data")
    write_raw_files(spec, config.paths.raw_dir)
    return config
