"""Experiment tracking with MLflow.

Every training run records its parameters, metrics and artefacts so results
are reproducible and comparable. If MLflow is not installed (e.g. in a slim
serving image), tracking silently becomes a no-op instead of failing.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from smart_maintenance.config import get_settings

logger = logging.getLogger(__name__)

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

try:  # pragma: no cover - exercised implicitly
    import mlflow
except ImportError:  # pragma: no cover
    mlflow = None


def mlflow_available() -> bool:
    return mlflow is not None


def _flatten(params: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = value if isinstance(value, int | float | str | bool) else str(value)
    return flat


class Run:
    """Handle passed to the training code; all methods are safe without MLflow."""

    def __init__(self, active: bool):
        self.active = active
        self.metrics: dict[str, float] = {}
        self.params: dict[str, Any] = {}

    @property
    def run_id(self) -> str | None:
        if self.active and mlflow.active_run():
            return mlflow.active_run().info.run_id
        return None

    def log_params(self, params: Mapping[str, Any]) -> None:
        flat = _flatten(params)
        self.params.update(flat)
        if self.active:
            mlflow.log_params(flat)

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        clean = {k: float(v) for k, v in metrics.items()}
        self.metrics.update(clean)
        if self.active:
            mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path: Path) -> None:
        if self.active:
            mlflow.log_artifact(str(path))

    def set_tags(self, tags: Mapping[str, str]) -> None:
        if self.active:
            mlflow.set_tags(dict(tags))


@contextlib.contextmanager
def start_run(
    experiment: str,
    run_name: str | None = None,
    tracking_uri: str | None = None,
    enabled=True,
) -> Iterator[Run]:
    """Open an MLflow run (or a no-op run) for the duration of the block."""
    if not (enabled and mlflow_available()):
        yield Run(active=False)
        return
    mlflow.set_tracking_uri(tracking_uri or get_settings().mlflow_tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name):
        logger.info("MLflow run started for experiment %s", experiment)
        yield Run(active=True)
