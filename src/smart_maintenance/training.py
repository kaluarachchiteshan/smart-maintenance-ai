"""Training orchestration: fit, calibrate, evaluate, track and register.

``train_subset`` runs the full pipeline for one C-MAPSS subset:

1. load, label and featurise the data;
2. estimate out-of-sample errors with K-fold cross-validation over *engines*
   (never splitting one engine across folds, so there is no leakage);
3. train each candidate model on all training engines and calibrate
   conformal intervals from the cross-validated errors (cross-conformal);
4. evaluate on the official test set at each engine's last cycle;
5. log everything to MLflow, package the best model as a bundle and
   promote it in the registry if it beats the current champion.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from smart_maintenance import __version__
from smart_maintenance.config import get_settings
from smart_maintenance.data.labels import last_cycles
from smart_maintenance.data.loader import SUBSET_INFO
from smart_maintenance.features.pipeline import prepare_subset
from smart_maintenance.mlops.drift import DriftMonitor
from smart_maintenance.mlops.registry import ModelRegistry
from smart_maintenance.mlops.tracking import start_run
from smart_maintenance.models.base import RULModel
from smart_maintenance.models.failure_modes import (
    FailureModeClassifier,
    FailureModeLabeler,
)
from smart_maintenance.models.metrics import (
    interval_coverage,
    mean_interval_width,
    regression_report,
)
from smart_maintenance.models.uncertainty import ConformalRUL, engine_folds
from smart_maintenance.serving import ModelBundle

logger = logging.getLogger(__name__)


def _model_factory(name: str, features: list[str], seed: int) -> RULModel:
    if name == "linear":
        from smart_maintenance.models.linear import LinearRUL

        return LinearRUL(features)
    if name == "xgboost":
        from smart_maintenance.models.gbm import XGBoostRUL

        return XGBoostRUL(features, random_state=seed)
    if name == "lstm":
        from smart_maintenance.models.sequence import LSTMRUL

        return LSTMRUL(features, random_state=seed)
    raise ValueError(f"Unknown model {name!r}; expected linear, xgboost or lstm")


@dataclass
class TrainingResult:
    subset: str
    leaderboard: pd.DataFrame
    best_model: str
    bundle_path: Path | None
    promoted: bool
    metrics: dict[str, float] = field(default_factory=dict)


def cross_validated_residuals(name, data, folds, seed):
    """Out-of-fold predictions and residuals over engine-level folds."""
    preds, residuals = [], []
    for fold in folds:
        held_out = data.train["unit"].isin(fold)
        model = _model_factory(name, data.features, seed).fit(data.train[~held_out])
        pred = model.predict(data.train[held_out])
        preds.append(pred)
        residuals.append(data.train.loc[held_out, "rul"].to_numpy(float) - pred)
    return np.concatenate(preds), np.concatenate(residuals)


def evaluate(conformal: ConformalRUL, test: pd.DataFrame) -> dict[str, float]:
    """Score on each test engine's last observed cycle (the benchmark protocol)."""
    interval = conformal.predict_interval(test)
    scored = test.assign(pred=interval.mean, lower=interval.lower, upper=interval.upper)
    last = last_cycles(scored)
    report = regression_report(last["rul"], last["pred"])
    report["coverage"] = interval_coverage(last["rul"], last["lower"], last["upper"])
    report["interval_width"] = mean_interval_width(last["lower"], last["upper"])
    return report


def train_subset(
    subset: str = "FD001",
    models: tuple[str, ...] = ("linear", "xgboost"),
    confidence: float = 0.9,
    raw_dir: Path | None = None,
    output_dir: Path | None = None,
    track: bool = True,
    register: bool = True,
    seed: int = 42,
    n_folds: int = 5,
) -> TrainingResult:
    subset = subset.upper()
    settings = get_settings()
    output_dir = Path(output_dir or settings.models_dir)
    data = prepare_subset(subset, raw_dir=raw_dir)
    folds = engine_folds(data.train["unit"].unique(), n_folds, seed)

    rows, fitted = [], {}
    with start_run(
        f"rul-{subset.lower()}", run_name=f"{subset}-{'-'.join(models)}", enabled=track
    ) as run:
        run.log_params(
            {
                "subset": subset,
                "models": ",".join(models),
                "confidence": confidence,
                "n_features": len(data.features),
                "sensors": ",".join(data.pipeline.sensors),
                "train_engines": int(data.train["unit"].nunique()),
                "cv_folds": n_folds,
            }
        )
        for name in models:
            logger.info("Training %s on %s", name, subset)
            pred, residual = cross_validated_residuals(name, data, folds, seed)
            model = _model_factory(name, data.features, seed).fit(data.train)
            conformal = ConformalRUL(model, confidence=confidence)
            conformal.calibrate_residuals(pred, residual)
            metrics = evaluate(conformal, data.test)
            run.log_metrics({f"{name}.{k}": v for k, v in metrics.items()})
            rows.append({"model": name, **metrics})
            fitted[name] = conformal

        leaderboard = pd.DataFrame(rows).set_index("model").sort_values("rmse")
        best = str(leaderboard.index[0])
        run.log_metrics({f"best.{k}": v for k, v in leaderboard.loc[best].items()})
        run.set_tags({"best_model": best, "package_version": __version__})
        bundle = _build_bundle(data, best, fitted[best], subset, leaderboard)
        bundle_path = output_dir / f"{subset.lower()}_{best}.joblib"
        bundle.save(bundle_path)
        run.log_artifact(bundle_path)
        promoted = False
        if register:
            registry = ModelRegistry(output_dir)
            mv = registry.register(
                f"rul-{subset.lower()}",
                bundle_path,
                leaderboard.loc[best].to_dict(),
                run_id=run.run_id,
                tags={"model": best},
            )
            bundle.metadata["version"] = f"{mv.name}:v{mv.version}"
            bundle.save(bundle_path)
            promoted = registry.promote_if_better(mv.name, mv.version)
    return TrainingResult(
        subset,
        leaderboard,
        best,
        bundle_path,
        promoted,
        leaderboard.loc[best].to_dict(),
    )


def _build_bundle(data, best, conformal, subset, leaderboard) -> ModelBundle:
    n_modes = SUBSET_INFO[subset]["fault_modes"]
    labels = FailureModeLabeler(n_modes).fit(data.train, data.pipeline.sensors).labels_
    fm = FailureModeClassifier(data.features).fit(data.train, labels)
    explainer = None
    if best == "xgboost":
        from smart_maintenance.explain.shap_explainer import RULExplainer

        explainer = RULExplainer(conformal.model, data.features, background=data.train)
    drift = DriftMonitor(data.pipeline.sensors).fit(data.train)
    return ModelBundle(
        subset=subset,
        pipeline=data.pipeline,
        model=conformal.model,
        conformal=conformal,
        failure_modes=fm,
        explainer=explainer,
        drift_monitor=drift,
        metadata={
            "model": best,
            "metrics": leaderboard.loc[best].to_dict(),
            "leaderboard": leaderboard.reset_index().to_dict("records"),
            "package_version": __version__,
        },
    )
