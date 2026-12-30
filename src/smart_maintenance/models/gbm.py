"""Gradient-boosted tree RUL regressor on rolling-window features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from smart_maintenance.models.base import RULModel


class XGBoostRUL(RULModel):
    """Gradient-boosted trees on rolling-window features."""

    name = "xgboost"

    def __init__(self, features, rul_cap=125.0, random_state: int = 42, **params):
        super().__init__(features, rul_cap)
        defaults = dict(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=5,
            reg_lambda=1.0,
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        )
        defaults.update(params)
        self.model = XGBRegressor(**defaults)

    def fit(self, train: pd.DataFrame, target: str = "rul") -> XGBoostRUL:
        self.model.fit(train[self.features], train[target])
        return self

    def _predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(df[self.features])

    def feature_importance(self) -> pd.Series:
        return pd.Series(self.model.feature_importances_, index=self.features).sort_values(
            ascending=False
        )
