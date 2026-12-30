"""Linear RUL baseline: the reference every other model must beat."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from smart_maintenance.models.base import RULModel


class LinearRUL(RULModel):
    """Ridge regression baseline: the reference every other model must beat."""

    name = "linear"

    def __init__(self, features, rul_cap=125.0, alpha: float = 1.0):
        super().__init__(features, rul_cap)
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, train: pd.DataFrame, target: str = "rul") -> LinearRUL:
        self.model.fit(train[self.features], train[target])
        return self

    def _predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(df[self.features])
