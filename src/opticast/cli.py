"""Command-line entry point: ``opticast <stage>``.

Day 1 stages:
    opticast data                 build sales.parquet from the Kaggle files in data/raw
    opticast data-synthetic       generate synthetic raw files, then build from them

Day 2:
    opticast eda                  EDA on days up to d_1829 only: classes, flags, figures, report

Day 3:
    opticast baselines            score Seasonal Naive, Croston-SBA and empirical on F1-F3

Day 4:
    opticast lgbm-benchmark       time one Tweedie and one quantile LightGBM fit on F1
    opticast lgbm                 score LightGBM daily models (all Tweedie powers) on F1-F3

Day 5:
    opticast quantiles            P-day quantile models, raw coverage, conformal decision
                                  (--periods 10 runs P = 10 only; default: all configured P)
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from opticast.config import (
    find_repo_root,
    load_backtest_config,
    load_data_config,
    load_eda_config,
)
from opticast.data.ingest import IngestError, run_ingest
from opticast.data.synthetic import SyntheticSpec, synthetic_config, write_raw_files
from opticast.data.validate import DataValidationError
from opticast.utils.logging import configure_logging, get_logger

if TYPE_CHECKING:
    from opticast.backtest.runner import Tracker
    from opticast.config import ForecastConfig, InventoryConfig
    from opticast.models.lgbm import LgbmSettings

log = get_logger(__name__)


def _cmd_data(_: argparse.Namespace) -> int:
    try:
        result = run_ingest(load_data_config())
    except (IngestError, DataValidationError) as error:
        log.error("data.failed", extra={"error": str(error)})
        return 1
    stats = result.manifest["stats"]
    log.info(
        "data.ok",
        extra={
            "rows": stats["rows"],
            "items": stats["items"],
            "manifest": str(result.manifest_file),
        },
    )
    return 0


def _cmd_data_synthetic(args: argparse.Namespace) -> int:
    spec = SyntheticSpec(n_days=args.days, items_per_dept=args.items_per_dept, seed=args.seed)
    data_dir = Path(args.out) if args.out else find_repo_root() / "data" / "synthetic"
    config = synthetic_config(load_data_config(), spec, data_dir)
    write_raw_files(spec, config.paths.raw_dir)
    try:
        result = run_ingest(config)
    except (IngestError, DataValidationError) as error:
        log.error("data_synthetic.failed", extra={"error": str(error)})
        return 1
    log.info("data_synthetic.ok", extra={"rows": result.manifest["rows"], "dir": str(data_dir)})
    return 0


def _cmd_eda(_: argparse.Namespace) -> int:
    from opticast.eda.run import run_eda  # noqa: PLC0415  (matplotlib/statsforecast are slow)

    try:
        result = run_eda(load_data_config(), load_backtest_config(), load_eda_config())
    except (FileNotFoundError, ValueError) as error:
        log.error("eda.failed", extra={"error": str(error)})
        return 1
    log.info(
        "eda.ok",
        extra={"report": str(result.report_file), "classes": result.summary["class_counts"]},
    )
    return 0


def _cmd_baselines(args: argparse.Namespace) -> int:
    from opticast.backtest.stage import run_baselines  # noqa: PLC0415
    from opticast.config import load_forecast_config, load_inventory_config  # noqa: PLC0415

    repo = find_repo_root()
    tracker = None
    if not args.no_mlflow:
        from opticast.tracking import MlflowTracker  # noqa: PLC0415

        tracker = MlflowTracker("opticast-validation", repo)
    results = run_baselines(
        load_data_config(),
        load_backtest_config(),
        load_forecast_config(),
        load_inventory_config(),
        repo_root=repo,
        tracker=tracker,
    )
    log.info(
        "baselines.ok", extra={"rows": len(results), "report": "reports/validation/baselines.md"}
    )
    return 0


@dataclass(frozen=True)
class _LgbmInputs:
    repo: Path
    forecast: ForecastConfig
    inventory: InventoryConfig
    settings: LgbmSettings
    tracker: Tracker | None


def _lgbm_inputs(args: argparse.Namespace) -> _LgbmInputs:
    from opticast.config import load_forecast_config, load_inventory_config  # noqa: PLC0415
    from opticast.models.lgbm_stage import settings_from_repo  # noqa: PLC0415

    repo = find_repo_root()
    forecast_cfg = load_forecast_config()
    tracker: Tracker | None = None
    if not args.no_mlflow:
        from opticast.tracking import MlflowTracker  # noqa: PLC0415

        tracker = MlflowTracker("opticast-validation", repo)
    return _LgbmInputs(
        repo,
        forecast_cfg,
        load_inventory_config(),
        settings_from_repo(repo, forecast_cfg.seed),
        tracker,
    )


def _cmd_lgbm_benchmark(args: argparse.Namespace) -> int:
    from opticast.models.lgbm_stage import run_benchmark  # noqa: PLC0415

    x = _lgbm_inputs(args)
    result = run_benchmark(
        load_data_config(),
        load_backtest_config(),
        x.settings,
        x.forecast,
        x.inventory,
        repo_root=x.repo,
        tracker=x.tracker,
    )
    keys = (
        "point_wall_s",
        "quantile_wall_s",
        "daily_grid_estimate_min",
        "period_estimate_min_per_p",
    )
    log.info("lgbm_benchmark.ok", extra={k: result[k] for k in keys})
    return 0


def _cmd_lgbm(args: argparse.Namespace) -> int:
    from opticast.models.lgbm_stage import run_lgbm_daily  # noqa: PLC0415

    x = _lgbm_inputs(args)
    results = run_lgbm_daily(
        load_data_config(),
        load_backtest_config(),
        x.settings,
        x.forecast,
        repo_root=x.repo,
        tracker=x.tracker,
    )
    log.info("lgbm.ok", extra={"rows": len(results), "report": "reports/validation/lgbm_daily.md"})
    return 0


def _cmd_quantiles(args: argparse.Namespace) -> int:
    from opticast.calibration.stage import run_quantiles  # noqa: PLC0415
    from opticast.config import ConfigError  # noqa: PLC0415

    x = _lgbm_inputs(args)
    configured = list(x.inventory.protection_periods)
    periods = args.periods or configured
    unknown = sorted(set(periods) - set(configured))
    if unknown:
        log.error(
            "quantiles.failed", extra={"error": f"P not in configs/inventory.yaml: {unknown}"}
        )
        return 1
    try:
        results, decision = run_quantiles(
            load_data_config(),
            load_backtest_config(),
            x.forecast,
            repo_root=x.repo,
            periods=periods,
            tracker=x.tracker,
        )
    except ConfigError as error:
        log.error("quantiles.failed", extra={"error": str(error)})
        return 1
    switched = [
        f"{d['model']}/{d['product']}/{d['P']}" for d in decision["decisions"] if d["conformal"]
    ]
    log.info(
        "quantiles.ok",
        extra={
            "rows": len(results),
            "conformal_on": switched,
            "report": "reports/validation/quantiles.md",
        },
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser (kept separate so it can be tested)."""
    parser = argparse.ArgumentParser(
        prog="opticast", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data", help="Build processed sales from Kaggle raw files")
    data.set_defaults(func=_cmd_data)

    synth = sub.add_parser("data-synthetic", help="Generate and build a synthetic dataset")
    synth.add_argument("--days", type=int, default=200)
    synth.add_argument("--items-per-dept", type=int, default=3)
    synth.add_argument("--seed", type=int, default=42)
    synth.add_argument("--out", default=None, help="Output folder (default data/synthetic)")
    synth.set_defaults(func=_cmd_data_synthetic)

    eda = sub.add_parser("eda", help="Exploratory analysis up to d_1829 (before fold F1)")
    eda.set_defaults(func=_cmd_eda)

    base = sub.add_parser("baselines", help="Score baselines on validation folds F1-F3")
    base.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging")
    base.set_defaults(func=_cmd_baselines)

    bench = sub.add_parser("lgbm-benchmark", help="Time LightGBM fits on F1")
    bench.add_argument("--no-mlflow", action="store_true")
    bench.set_defaults(func=_cmd_lgbm_benchmark)

    lgbm = sub.add_parser("lgbm", help="Score LightGBM daily models on F1-F3")
    lgbm.add_argument("--no-mlflow", action="store_true")
    lgbm.set_defaults(func=_cmd_lgbm)

    quant = sub.add_parser("quantiles", help="P-day quantiles and calibration on F0-F3")
    quant.add_argument("--no-mlflow", action="store_true")
    quant.add_argument(
        "--periods", type=int, nargs="+", default=None, help="P values (default: all configured)"
    )
    quant.set_defaults(func=_cmd_quantiles)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the chosen stage; returns a process exit code."""
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    exit_code: int = args.func(args)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
