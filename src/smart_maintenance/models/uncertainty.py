"""Calibrated prediction intervals with split conformal prediction.

A point estimate such as "38 cycles" is not enough to plan maintenance; the
planner needs a bound it can trust, e.g. "at least 25 cycles with 90 %
confidence". Split conformal prediction gives distribution-free intervals:
residuals of a model on held-out *calibration engines* define how wide the
interval must be to reach the target coverage.

Errors grow with the predicted RUL (a healthy engine is hard to date), so
residual quantiles are computed per predicted-RUL bin (Mondrian conformal),
giving narrow intervals near failure where precision matters most.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from smart_maintenance.models.base import RULModel


@dataclass
class IntervalPrediction:
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    confidence: float

    def to_frame(self, index=None) -> pd.DataFrame:
        return pd.DataFrame(
            {"rul_mean": self.mean, "rul_lower": self.lower, "rul_upper": self.upper},
            index=index,
        )


def engine_folds(units, n_folds: int = 5, random_state: int = 42) -> list[np.ndarray]:
    """Partition engine ids into ``n_folds`` disjoint groups for cross-conformal."""
    units = np.asarray(sorted(set(units)))
    shuffled = np.random.default_rng(random_state).permutation(units)
    return [np.sort(fold) for fold in np.array_split(shuffled, n_folds)]


def split_units(units, calibration_fraction: float = 0.2, random_state: int = 42):
    """Split engine ids into (fit_units, calibration_units)."""
    units = np.asarray(sorted(set(units)))
    rng = np.random.default_rng(random_state)
    shuffled = rng.permutation(units)
    n_cal = max(1, round(len(units) * calibration_fraction))
    return np.sort(shuffled[n_cal:]), np.sort(shuffled[:n_cal])


@dataclass
class ConformalRUL:
    """Wrap a fitted RUL model with Mondrian split-conformal intervals."""

    model: RULModel
    confidence: float = 0.9
    bin_edges: tuple[float, ...] = (25.0, 50.0, 75.0, 100.0)
    min_bin_size: int = 30
    quantiles_: dict[int, tuple[float, float]] = field(default_factory=dict)

    def _bins(self, pred: np.ndarray) -> np.ndarray:
        return np.digitize(pred, self.bin_edges)

    def calibrate(self, calibration: pd.DataFrame, target: str = "rul") -> ConformalRUL:
        """Calibrate on engines the model has never seen (split conformal)."""
        pred = self.model.predict(calibration)
        return self.calibrate_residuals(pred, calibration[target].to_numpy(float) - pred)

    def calibrate_residuals(self, pred: np.ndarray, residual: np.ndarray) -> ConformalRUL:
        """Calibrate from out-of-sample predictions and residuals (e.g. cross-conformal)."""
        pred, residual = np.asarray(pred, float), np.asarray(residual, float)
        alpha = 1.0 - self.confidence
        bins = self._bins(pred)
        global_q = self._quantiles(residual, alpha)
        self.quantiles_ = {}
        for b in range(len(self.bin_edges) + 1):
            r = residual[bins == b]
            self.quantiles_[b] = (
                self._quantiles(r, alpha) if len(r) >= self.min_bin_size else global_q
            )
        return self

    @staticmethod
    def _quantiles(residual: np.ndarray, alpha: float) -> tuple[float, float]:
        """Finite-sample corrected lower/upper residual quantiles."""
        n = len(residual)
        lo_level = max(0.0, np.floor((n + 1) * alpha / 2) / n)
        hi_level = min(1.0, np.ceil((n + 1) * (1 - alpha / 2)) / n)
        return float(np.quantile(residual, lo_level)), float(np.quantile(residual, hi_level))

    def predict_interval(self, df: pd.DataFrame) -> IntervalPrediction:
        if not self.quantiles_:
            raise RuntimeError("ConformalRUL must be calibrated first")
        mean = self.model.predict(df)
        q = np.array([self.quantiles_[b] for b in self._bins(mean)])
        lower = np.clip(mean + q[:, 0], 0.0, None)
        upper = np.clip(mean + q[:, 1], 0.0, None)
        return IntervalPrediction(
            mean, np.minimum(lower, mean), np.maximum(upper, mean), self.confidence
        )
