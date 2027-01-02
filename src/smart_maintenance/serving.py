"""Deployable model bundle: everything needed to score live engines.

A bundle packages the fitted feature pipeline, the RUL model, its conformal
calibration, the failure-mode classifier, the explainer and the drift
reference, so the API, the stream processor and the dashboard all produce
identical predictions from raw sensor history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from smart_maintenance.data.labels import last_cycles
from smart_maintenance.features.pipeline import FeaturePipeline
from smart_maintenance.models.base import RULModel
from smart_maintenance.models.failure_modes import FailureModeClassifier
from smart_maintenance.models.uncertainty import ConformalRUL

RISK_THRESHOLDS = {"critical": 20.0, "high": 50.0, "medium": 100.0}


def risk_level(rul_lower: float, thresholds: dict[str, float] = RISK_THRESHOLDS) -> str:
    for level in ("critical", "high", "medium"):
        if rul_lower <= thresholds[level]:
            return level
    return "low"


@dataclass
class ModelBundle:
    subset: str
    pipeline: FeaturePipeline
    model: RULModel
    conformal: ConformalRUL
    failure_modes: FailureModeClassifier | None = None
    explainer: Any | None = None
    drift_monitor: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def version(self) -> str:
        return str(self.metadata.get("version", "dev"))

    def featurise(self, history: pd.DataFrame) -> pd.DataFrame:
        """Raw C-MAPSS-format history (unit, cycle, settings, sensors) -> features."""
        return self.pipeline.transform(history)

    def predict_fleet(self, history: pd.DataFrame, n_factors: int = 3) -> pd.DataFrame:
        """One row per engine, scored at its latest cycle."""
        features = self.featurise(history)
        interval = self.conformal.predict_interval(features)
        scored = features.assign(
            rul_mean=interval.mean, rul_lower=interval.lower, rul_upper=interval.upper
        )
        latest = last_cycles(scored)
        out = latest[["unit", "cycle", "rul_mean", "rul_lower", "rul_upper"]].copy()
        out["risk"] = [risk_level(v) for v in out["rul_lower"]]
        if self.failure_modes is not None:
            out["failure_mode"] = self.failure_modes.predict(latest).to_numpy()
        else:
            out["failure_mode"] = None
        if self.explainer is not None:
            out["top_factors"] = [
                [f.as_tuple() for f in self.explainer.top_factors(latest.iloc[[i]], n_factors)]
                for i in range(len(latest))
            ]
        else:
            out["top_factors"] = [[] for _ in range(len(latest))]
        return out.reset_index(drop=True)

    def predict_interval_for_history(self, history: pd.DataFrame) -> tuple[float, float, float]:
        """Latest (mean, lower, upper) for a single engine: the stream predictor hook."""
        row = self.predict_fleet(history, n_factors=0).iloc[-1]
        return float(row.rul_mean), float(row.rul_lower), float(row.rul_upper)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @staticmethod
    def load(path: Path) -> ModelBundle:
        return joblib.load(path)
