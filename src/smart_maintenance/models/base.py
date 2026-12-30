"""Common interface and persistence for RUL regressors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class RULModel(ABC):
    """Predicts remaining useful life (in cycles) from featurised trajectories."""

    name: str = "base"

    def __init__(self, features: list[str], rul_cap: float = 125.0):
        self.features = list(features)
        self.rul_cap = rul_cap

    @abstractmethod
    def fit(self, train: pd.DataFrame, target: str = "rul") -> RULModel: ...

    @abstractmethod
    def _predict(self, df: pd.DataFrame) -> np.ndarray: ...

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict RUL for every row, clipped to the physically valid range."""
        return np.clip(self._predict(df), 0.0, self.rul_cap)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path) -> RULModel:
        return joblib.load(path)
