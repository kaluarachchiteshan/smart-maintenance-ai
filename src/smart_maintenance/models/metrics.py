"""Evaluation metrics for RUL prediction.

Besides RMSE and MAE, the PHM08 challenge scoring function is reported. It is
asymmetric: predicting failure too late (over-estimating RUL) is penalised
more than predicting it too early, matching the real cost of a missed failure.
"""

from __future__ import annotations

import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_pred - y_true)))


def phm08_score(y_true, y_pred) -> float:
    """sum(exp(-d/13) - 1) for early and sum(exp(d/10) - 1) for late predictions."""
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def interval_coverage(y_true, lower, upper) -> float:
    y_true = np.asarray(y_true, float)
    return float(np.mean((y_true >= np.asarray(lower)) & (y_true <= np.asarray(upper))))


def mean_interval_width(lower, upper) -> float:
    return float(np.mean(np.asarray(upper, float) - np.asarray(lower, float)))


def regression_report(y_true, y_pred) -> dict[str, float]:
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "phm08_score": phm08_score(y_true, y_pred),
    }
