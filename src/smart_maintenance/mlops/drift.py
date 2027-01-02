"""Data drift monitoring for model inputs.

Models silently degrade when live data stops resembling the training data
(sensor recalibration, new operating regimes, firmware changes). Each feature
is compared with its training reference using the Population Stability Index
(PSI, the industry standard in model risk management) and the two-sample
Kolmogorov-Smirnov statistic.

PSI < 0.1: stable; 0.1-0.25: moderate shift (watch); > 0.25: significant
shift (investigate and consider retraining).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PSI_WARN = 0.1
PSI_ALERT = 0.25


def psi(reference, current, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index using reference-quantile bins."""
    reference = np.asarray(reference, float)
    current = np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def ks_statistic(reference, current) -> float:
    """Maximum distance between the two empirical CDFs."""
    reference = np.sort(np.asarray(reference, float))
    current = np.sort(np.asarray(current, float))
    grid = np.concatenate([reference, current])
    cdf_ref = np.searchsorted(reference, grid, side="right") / len(reference)
    cdf_cur = np.searchsorted(current, grid, side="right") / len(current)
    return float(np.max(np.abs(cdf_ref - cdf_cur)))


def status_for(value: float) -> str:
    return "alert" if value > PSI_ALERT else "warn" if value > PSI_WARN else "ok"


@dataclass
class DriftReport:
    features: pd.DataFrame  # index: feature; columns: psi, ks, status
    status: str
    drifted: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if not self.drifted:
            return "No significant drift detected."
        return f"Drift {self.status.upper()} on {len(self.drifted)} feature(s): " + ", ".join(
            self.drifted[:5]
        )


@dataclass
class DriftMonitor:
    """Keeps the training reference and scores new batches against it."""

    columns: list[str]
    bins: int = 10
    reference_: pd.DataFrame | None = None

    def fit(self, reference: pd.DataFrame) -> DriftMonitor:
        self.reference_ = reference[self.columns].copy()
        return self

    def check(self, current: pd.DataFrame) -> DriftReport:
        if self.reference_ is None:
            raise RuntimeError("DriftMonitor must be fitted first")
        rows = []
        for col in self.columns:
            value = psi(self.reference_[col], current[col], self.bins)
            rows.append(
                {
                    "feature": col,
                    "psi": value,
                    "ks": ks_statistic(self.reference_[col], current[col]),
                    "status": status_for(value),
                }
            )
        table = pd.DataFrame(rows).set_index("feature").sort_values("psi", ascending=False)
        drifted = table.index[table["status"] != "ok"].tolist()
        overall = "alert" if (table["status"] == "alert").any() else "warn" if drifted else "ok"
        return DriftReport(table, overall, drifted)
