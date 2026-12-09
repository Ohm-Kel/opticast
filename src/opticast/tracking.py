"""MLflow tracking with a SQLite backend and local artifact storage.

SQLite (not the plain file store) is used because the model registry and its aliases
(``champion``/``challenger``) need a database-backed store. Defaults:
    tracking URI   sqlite:///<repo>/mlflow/mlflow.db
    artifacts      <repo>/mlflow/artifacts
Override with ``MLFLOW_TRACKING_URI``. MLflow is a development tool here: the deployed API
reads versioned artifact bundles and never talks to MLflow (ADR 0005).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from opticast.utils.logging import get_logger

log = get_logger(__name__)


def default_tracking_uri(repo_root: Path) -> str:
    return f"sqlite:///{(repo_root / 'mlflow' / 'mlflow.db').as_posix()}"


class MlflowTracker:
    """Logs one MLflow run per call to ``log_run`` under a named experiment."""

    def __init__(self, experiment: str, repo_root: Path, tracking_uri: str | None = None) -> None:
        import mlflow  # noqa: PLC0415  (heavy import, only when tracking is used)

        self._mlflow = mlflow
        (repo_root / "mlflow").mkdir(parents=True, exist_ok=True)
        uri = (
            tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or default_tracking_uri(repo_root)
        )
        mlflow.set_tracking_uri(uri)
        if mlflow.get_experiment_by_name(experiment) is None:
            artifacts = (repo_root / "mlflow" / "artifacts").resolve().as_uri()
            mlflow.create_experiment(experiment, artifact_location=artifacts)
        mlflow.set_experiment(experiment)
        self.uri = uri

    def log_run(
        self, run_name: str, params: dict[str, Any], metrics: dict[str, float], tags: dict[str, str]
    ) -> None:
        with self._mlflow.start_run(run_name=run_name):
            self._mlflow.log_params(params)
            self._mlflow.log_metrics(metrics)
            self._mlflow.set_tags(tags)
