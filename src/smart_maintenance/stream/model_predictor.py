"""Plug the production model bundle into the stream processor.

``python -m smart_maintenance.stream.run process --predictor
smart_maintenance.stream.model_predictor:champion_predictor()`` scores every
engine's rolling history with the registry champion for ``SM_SUBSET``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from smart_maintenance.mlops.registry import ModelRegistry
from smart_maintenance.serving import ModelBundle


def load_champion(subset: str | None = None, models_dir: Path | None = None) -> ModelBundle:
    subset = (subset or os.environ.get("SM_SUBSET", "FD001")).lower()
    champion = ModelRegistry(models_dir).champion(f"rul-{subset}")
    if champion is None:
        raise RuntimeError(
            f"No production model for {subset.upper()}; run `smart-maintenance train` first"
        )
    return ModelBundle.load(Path(champion.path))


def bundle_predictor(bundle: ModelBundle):
    """Return a ``history -> (mean, lower, upper)`` callable for the processor."""

    def predict(history: pd.DataFrame) -> tuple[float, float, float]:
        frame = history.copy()
        if "unit" not in frame.columns:
            frame["unit"] = 1
        return bundle.predict_interval_for_history(frame)

    return predict


def champion_predictor(subset: str | None = None):
    return bundle_predictor(load_champion(subset))
