"""Command-line entry point: ``opticast <stage>``.

Day 1 stages:
    opticast data                 build sales.parquet from the Kaggle files in data/raw
    opticast data-synthetic       generate synthetic raw files, then build from them

Day 2:
    opticast eda                  EDA on days up to d_1829 only: classes, flags, figures, report

Day 3:
    opticast baselines            score Seasonal Naive, Croston-SBA and empirical on F1-F3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the chosen stage; returns a process exit code."""
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    exit_code: int = args.func(args)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
