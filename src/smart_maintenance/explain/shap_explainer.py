"""SHAP explanations translated into engineering language.

Raw SHAP values are attached to model inputs such as ``s_11_mean15``. An
engineer needs "HPC outlet static pressure (Ps30)" instead, so contributions
of every feature derived from the same sensor are summed and labelled with the
sensor's physical meaning. A negative contribution means the sensor is
pulling the predicted RUL *down*, i.e. it signals degradation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from smart_maintenance.data.loader import SENSOR_DESCRIPTIONS

_SENSOR = re.compile(r"^(s_\d+)")


def sensor_of(feature: str) -> str:
    """Base sensor of a derived feature (``s_11_mean15`` -> ``s_11``)."""
    match = _SENSOR.match(feature)
    return match.group(1) if match else feature


def describe(sensor: str) -> str:
    return SENSOR_DESCRIPTIONS.get(sensor, "Engine age (cycles)" if sensor == "cycle" else sensor)


@dataclass(frozen=True)
class Factor:
    sensor: str
    description: str
    contribution: float  # cycles of RUL added (+) or removed (-)

    def as_tuple(self) -> tuple[str, float]:
        return self.description, round(self.contribution, 2)


class RULExplainer:
    """Tree SHAP for gradient-boosted RUL models, aggregated per sensor."""

    def __init__(self, model, features: list[str], background: pd.DataFrame | None = None):
        import shap  # imported lazily: optional dependency

        self.features = list(features)
        booster = getattr(model, "model", model)
        data = (
            None
            if background is None
            else background[self.features].sample(min(len(background), 100), random_state=0)
        )
        self._explainer = shap.TreeExplainer(booster, data=data)
        self.expected_value = float(np.ravel(self._explainer.expected_value)[0])

    def shap_values(self, df: pd.DataFrame) -> pd.DataFrame:
        values = self._explainer.shap_values(df[self.features])
        return pd.DataFrame(values, columns=self.features, index=df.index)

    def sensor_contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        values = self.shap_values(df)
        return values.T.groupby(sensor_of).sum().T

    def top_factors(self, row: pd.DataFrame, n: int = 3, degrading_only: bool = True):
        """Strongest per-sensor drivers for one row (most negative first)."""
        contrib = self.sensor_contributions(row).iloc[0]
        if degrading_only:
            contrib = contrib[contrib < 0]
        ordered = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
        return [Factor(s, describe(s), float(v)) for s, v in ordered.head(n).items()]

    def global_importance(self, df: pd.DataFrame) -> pd.Series:
        """Mean absolute contribution per sensor over ``df``."""
        return self.sensor_contributions(df).abs().mean().sort_values(ascending=False)
