from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path

import pytest
import yaml

from opticast.config import ConfigError, load_backtest_config, load_data_config


def test_data_config_calendar_mapping(repo_root: Path) -> None:
    config = load_data_config(repo_root)
    assert config.date_of(1) == date(2011, 1, 29)
    assert config.date_of(1941) == date(2016, 5, 22)
    assert config.date_of(1914) == date(2016, 4, 25)  # first test day, a Monday
    assert config.d_of(date(2016, 2, 1)) == 1830
    assert config.store_id == "CA_1" and config.cat_id == "FOODS"


def test_backtest_folds_match_spec(repo_root: Path) -> None:
    config = load_backtest_config(repo_root)
    assert [f.name for f in config.folds] == ["F1", "F2", "F3", "F4"]
    assert config.test_fold.name == "F4"
    assert config.last_non_test_d == 1913
    assert config.eda_max_d == 1829
    assert all(f.window_end_d - f.window_start_d + 1 == 28 for f in config.folds)


def _copy_configs(repo_root: Path, tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text("")
    shutil.copytree(repo_root / "configs", tmp_path / "configs")
    return tmp_path


def test_overlapping_folds_rejected(repo_root: Path, tmp_path: Path) -> None:
    root = _copy_configs(repo_root, tmp_path)
    path = root / "configs" / "backtest.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["folds"][1].update(train_end_d=1850, window_start_d=1851, window_end_d=1878)
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="overlap"):
        load_backtest_config(root)


def test_inconsistent_last_day_rejected(repo_root: Path, tmp_path: Path) -> None:
    root = _copy_configs(repo_root, tmp_path)
    path = root / "configs" / "data.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["calendar"]["last_d"] = 1940
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="last_d"):
        load_data_config(root)
