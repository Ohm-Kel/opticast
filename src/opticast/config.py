"""Typed access to the YAML configuration in ``configs/``.

Configuration lives in YAML so it can be hashed and frozen for pre-registration;
this module turns it into immutable dataclasses so code never passes raw dicts around.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

import yaml

ROOT_ENV = "OPTICAST_ROOT"
DATA_DIR_ENV = "OPTICAST_DATA_DIR"


class ConfigError(ValueError):
    """Raised when a configuration file is missing or inconsistent."""


def find_repo_root(start: Path | None = None) -> Path:
    """Return the repository root (the folder holding ``pyproject.toml``).

    ``OPTICAST_ROOT`` overrides the search, which keeps tests and containers explicit.
    """
    env_root = os.environ.get(ROOT_ENV)
    if env_root:
        return Path(env_root).resolve()
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
            return candidate
    raise ConfigError("Could not find the repository root; set OPTICAST_ROOT.")


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Missing configuration file: {path}")
    with path.open(encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    if not isinstance(content, dict):
        raise ConfigError(f"Configuration file is not a mapping: {path}")
    return content


@dataclass(frozen=True)
class DataPaths:
    """Resolved file-system locations for raw, processed and audit data."""

    raw_dir: Path
    processed_dir: Path
    audit_dir: Path
    sales_csv: Path
    calendar_csv: Path
    prices_csv: Path
    processed_file: Path
    manifest_file: Path


@dataclass(frozen=True)
class DataConfig:
    """Scope of the study and calendar bounds."""

    store_id: str
    cat_id: str
    expected_raw_items: int
    first_date: date
    last_date: date
    last_d: int
    paths: DataPaths

    def date_of(self, d_num: int) -> date:
        """Map an M5 day index (``d_1`` = first date) to a calendar date."""
        return self.first_date + timedelta(days=d_num - 1)

    def d_of(self, day: date) -> int:
        """Map a calendar date to its M5 day index."""
        return (day - self.first_date).days + 1


@dataclass(frozen=True)
class Fold:
    """One rolling-origin fold; all bounds are inclusive M5 day indices."""

    name: str
    train_end_d: int
    window_start_d: int
    window_end_d: int
    role: str


@dataclass(frozen=True)
class BacktestConfig:
    """Fold layout and the EDA boundary."""

    horizon: int
    folds: tuple[Fold, ...]
    eda_max_d: int
    calibration_fold: Fold | None = None
    calibration_sources: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def validation_folds(self) -> tuple[Fold, ...]:
        return tuple(fold for fold in self.folds if fold.role == "validation")

    def fold(self, name: str) -> Fold:
        """Look up a fold (including the calibration fold) by name."""
        for candidate in (*self.folds, self.calibration_fold):
            if candidate is not None and candidate.name == name:
                return candidate
        raise ConfigError(f"Unknown fold {name!r}.")

    @property
    def test_fold(self) -> Fold:
        tests = [fold for fold in self.folds if fold.role == "test"]
        if len(tests) != 1:
            raise ConfigError("Exactly one fold must have role 'test'.")
        return tests[0]

    @property
    def last_non_test_d(self) -> int:
        """Last day any code may read without the explicit test flag."""
        return self.test_fold.window_start_d - 1


def load_data_config(root: Path | None = None) -> DataConfig:
    """Load ``configs/data.yaml`` and resolve its paths against the repository root."""
    repo = root or find_repo_root()
    raw = _read_yaml(repo / "configs" / "data.yaml")
    data_dir_override = os.environ.get(DATA_DIR_ENV)
    base = Path(data_dir_override).resolve() if data_dir_override else None

    paths_cfg = raw["paths"]

    def resolve(relative: str) -> Path:
        path = Path(relative)
        if base is not None and path.parts and path.parts[0] == "data":
            return base.joinpath(*path.parts[1:])
        return repo / path

    raw_dir = resolve(paths_cfg["raw_dir"])
    processed_dir = resolve(paths_cfg["processed_dir"])
    files = paths_cfg["raw_files"]
    paths = DataPaths(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        audit_dir=resolve(paths_cfg["audit_dir"]),
        sales_csv=raw_dir / files["sales"],
        calendar_csv=raw_dir / files["calendar"],
        prices_csv=raw_dir / files["prices"],
        processed_file=processed_dir / paths_cfg["processed_file"],
        manifest_file=processed_dir / paths_cfg["manifest_file"],
    )
    scope = raw["scope"]
    cal = raw["calendar"]
    config = DataConfig(
        store_id=str(scope["store_id"]),
        cat_id=str(scope["cat_id"]),
        expected_raw_items=int(scope["expected_raw_items"]),
        first_date=date.fromisoformat(str(cal["first_date"])),
        last_date=date.fromisoformat(str(cal["last_date"])),
        last_d=int(cal["last_d"]),
        paths=paths,
    )
    if config.date_of(config.last_d) != config.last_date:
        raise ConfigError("calendar.last_d does not match calendar.last_date.")
    return config


def load_backtest_config(root: Path | None = None) -> BacktestConfig:
    """Load ``configs/backtest.yaml`` and check the folds are ordered and non-overlapping."""
    repo = root or find_repo_root()
    raw = _read_yaml(repo / "configs" / "backtest.yaml")
    folds = tuple(
        Fold(
            name=str(item["name"]),
            train_end_d=int(item["train_end_d"]),
            window_start_d=int(item["window_start_d"]),
            window_end_d=int(item["window_end_d"]),
            role=str(item["role"]),
        )
        for item in raw["folds"]
    )
    horizon = int(raw["horizon"])
    for fold in folds:
        if fold.window_start_d != fold.train_end_d + 1:
            raise ConfigError(f"{fold.name}: window must start the day after training ends.")
        if fold.window_end_d - fold.window_start_d + 1 != horizon:
            raise ConfigError(f"{fold.name}: window length must equal the horizon.")
    for earlier, later in pairwise(folds):
        if later.window_start_d <= earlier.window_end_d:
            raise ConfigError(f"{earlier.name} and {later.name} overlap.")
    calibration_fold = None
    sources: dict[str, tuple[str, ...]] = {}
    if "calibration" in raw:
        cal = raw["calibration"]
        item = cal["fold"]
        calibration_fold = Fold(
            name=str(item["name"]),
            train_end_d=int(item["train_end_d"]),
            window_start_d=int(item["window_start_d"]),
            window_end_d=int(item["window_end_d"]),
            role="calibration",
        )
        sources = {str(k): tuple(str(v) for v in vals) for k, vals in cal["sources"].items()}
    config = BacktestConfig(
        horizon=horizon,
        folds=folds,
        eda_max_d=int(raw["eda_max_d"]),
        calibration_fold=calibration_fold,
        calibration_sources=sources,
    )
    _ = config.test_fold  # validates exactly one test fold
    _check_calibration(config)
    return config


def _check_calibration(config: BacktestConfig) -> None:
    """Calibration scores for a fold may only come from periods that end before it starts."""
    for target, names in config.calibration_sources.items():
        fold = config.fold(target)
        for name in names:
            source = config.fold(name)
            if source.window_end_d > fold.train_end_d:
                raise ConfigError(
                    f"{target} cannot be calibrated on {name}: {name} ends after {target}'s "
                    "training cutoff."
                )
        if not names:
            raise ConfigError(f"{target} has no calibration source.")


@dataclass(frozen=True)
class EdaConfig:
    """Settings for exploratory analysis (``configs/eda.yaml``)."""

    output_dir: Path
    adi_cutoff: float
    cv2_cutoff: float
    periods: tuple[int, ...]
    zero_run_rule: dict[str, Any]
    comparison_lookbacks: tuple[int, ...]
    comparison_alphas: tuple[float, ...]
    examples_per_category: int


def load_eda_config(root: Path | None = None) -> EdaConfig:
    """Load ``configs/eda.yaml``; ``output_dir`` is resolved against the repository root."""
    repo = root or find_repo_root()
    raw = _read_yaml(repo / "configs" / "eda.yaml")
    flag = raw["zero_run_flag"]
    alphas = tuple(float(a) for a in flag["comparison"]["alphas"])
    if not all(0.0 < a < 1.0 for a in alphas):
        raise ConfigError("zero_run_flag.comparison.alphas must be in (0, 1).")
    return EdaConfig(
        output_dir=repo / str(raw["output_dir"]),
        adi_cutoff=float(raw["demand_class"]["adi_cutoff"]),
        cv2_cutoff=float(raw["demand_class"]["cv2_cutoff"]),
        periods=tuple(int(p) for p in raw["decomposition"]["periods"]),
        zero_run_rule=dict(flag["sensitivity_rule"]),
        comparison_lookbacks=tuple(int(w) for w in flag["comparison"]["lookbacks"]),
        comparison_alphas=alphas,
        examples_per_category=int(flag["examples_per_category"]),
    )


@dataclass(frozen=True)
class ForecastConfig:
    """Quantile levels and baseline settings (``configs/forecast.yaml``)."""

    daily_levels: tuple[float, ...]
    protection_levels: tuple[float, ...]
    history_window: int
    sba_alpha: float
    seed: int
    conformal_trigger: float = 0.03
    conformal_check_levels: tuple[float, ...] = (0.80, 0.90)


@dataclass(frozen=True)
class InventoryConfig:
    """Replenishment timing (``configs/inventory.yaml``)."""

    review_period: int
    lead_time: int
    protection_periods: tuple[int, ...]

    @property
    def default_protection_period(self) -> int:
        return self.review_period + self.lead_time


def load_forecast_config(root: Path | None = None) -> ForecastConfig:
    """Load and check ``configs/forecast.yaml``."""
    repo = root or find_repo_root()
    raw = _read_yaml(repo / "configs" / "forecast.yaml")
    daily = tuple(float(v) for v in raw["daily_levels"])
    period = tuple(float(v) for v in raw["protection_levels"])
    for name, levels in (("daily_levels", daily), ("protection_levels", period)):
        if list(levels) != sorted(set(levels)) or not all(0 < v < 1 for v in levels):
            raise ConfigError(f"{name} must be strictly increasing and inside (0, 1).")
    for lower in (0.05, 0.10, 0.25):
        if lower not in daily or round(1 - lower, 6) not in {round(v, 6) for v in daily}:
            raise ConfigError("daily_levels must contain both ends of the 50/80/90% intervals.")
    alpha = float(raw["sba_alpha"])
    if alpha != 0.1:
        raise ConfigError("sba_alpha is fixed at 0.1 by the specification and is never tuned.")
    return ForecastConfig(
        daily_levels=daily,
        protection_levels=period,
        history_window=int(raw["history_window"]),
        sba_alpha=alpha,
        seed=int(raw["seed"]),
        conformal_trigger=float(raw.get("conformal", {}).get("trigger", 0.03)),
        conformal_check_levels=tuple(
            float(v) for v in raw.get("conformal", {}).get("check_levels", (0.80, 0.90))
        ),
    )


def load_inventory_config(root: Path | None = None) -> InventoryConfig:
    """Load ``configs/inventory.yaml``; the default P must come first in the list."""
    repo = root or find_repo_root()
    raw = _read_yaml(repo / "configs" / "inventory.yaml")
    cfg = InventoryConfig(
        review_period=int(raw["review_period"]),
        lead_time=int(raw["lead_time"]),
        protection_periods=tuple(int(p) for p in raw["protection_periods"]),
    )
    if not cfg.protection_periods or cfg.protection_periods[0] != cfg.default_protection_period:
        raise ConfigError("protection_periods must start with review_period + lead_time.")
    return cfg
