"""Operating-condition aware normalisation.

FD002 and FD004 mix six flight regimes (altitude, Mach, throttle) that shift
sensor levels far more than degradation does. Clustering the three operating
settings recovers the regime, and standardising each sensor *within* its
regime removes that shift so the remaining trend reflects wear.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from smart_maintenance.data.loader import SETTING_COLUMNS


@dataclass
class RegimeNormalizer:
    """Fit on training data, then transform train and test identically."""

    n_regimes: int = 1
    random_state: int = 42
    columns: list[str] = field(default_factory=list)
    _kmeans: KMeans | None = None
    _stats: dict[int, tuple[pd.Series, pd.Series]] = field(default_factory=dict)

    def regimes(self, df: pd.DataFrame) -> np.ndarray:
        if self.n_regimes == 1 or self._kmeans is None:
            return np.zeros(len(df), dtype=int)
        return self._kmeans.predict(df[SETTING_COLUMNS].round(1).to_numpy())

    def fit(self, df: pd.DataFrame, columns: list[str]) -> RegimeNormalizer:
        self.columns = list(columns)
        if self.n_regimes > 1:
            self._kmeans = KMeans(self.n_regimes, n_init=10, random_state=self.random_state)
            self._kmeans.fit(df[SETTING_COLUMNS].round(1).to_numpy())
        regime = self.regimes(df)
        self._stats = {}
        for r in np.unique(regime):
            part = df.loc[regime == r, self.columns]
            self._stats[int(r)] = (part.mean(), part.std().replace(0, 1.0))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._stats:
            raise RuntimeError("RegimeNormalizer must be fitted first")
        out = df.copy()
        regime = self.regimes(df)
        out["regime"] = regime
        values = out[self.columns].astype(float)
        for r, (mean, std) in self._stats.items():
            mask = regime == r
            values.loc[mask] = (values.loc[mask] - mean) / std
        out[self.columns] = values
        return out

    def fit_transform(self, df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        return self.fit(df, columns).transform(df)
