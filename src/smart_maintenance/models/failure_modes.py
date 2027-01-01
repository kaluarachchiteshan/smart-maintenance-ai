"""Failure-mode diagnosis: *what* is wearing out, not only *when*.

C-MAPSS FD003/FD004 engines fail through either high-pressure-compressor (HPC)
or fan degradation, but the dataset carries no fault labels. Labels are
recovered without supervision from each run-to-failure trajectory:

1. the degradation signature of an engine is the change of every normalised
   sensor between early life and end of life;
2. k-means groups the signatures;
3. clusters are named physically: fan degradation lowers the bypass ratio
   (s_15) while HPC degradation raises it.

A classifier then learns to recognise the mode from the window features of a
*partially* observed trajectory, so it can diagnose engines still in service.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

HPC = "hpc_degradation"
FAN = "fan_degradation"
FAILURE_MODE_NAMES = {HPC: "HPC degradation", FAN: "Fan degradation"}
BYPASS_RATIO = "s_15"


def degradation_signatures(
    df: pd.DataFrame, sensors: list[str], head: int = 20, tail: int = 20
) -> pd.DataFrame:
    """Per-engine change of each sensor between the first and last cycles."""
    ordered = df.sort_values(["unit", "cycle"])
    grouped = ordered.groupby("unit")
    early = grouped.head(head).groupby("unit")[sensors].mean()
    late = grouped.tail(tail).groupby("unit")[sensors].mean()
    return late - early


@dataclass
class FailureModeLabeler:
    """Unsupervised fault labels for run-to-failure engines."""

    n_modes: int = 1
    random_state: int = 42
    labels_: pd.Series = field(default_factory=lambda: pd.Series(dtype=object))

    def fit(self, normalised_train: pd.DataFrame, sensors: list[str]) -> FailureModeLabeler:
        units = np.sort(normalised_train["unit"].unique())
        if self.n_modes == 1:
            self.labels_ = pd.Series(HPC, index=units, name="failure_mode")
            return self
        if BYPASS_RATIO not in sensors:
            raise ValueError(f"{BYPASS_RATIO} is required to name fault clusters")
        sig = degradation_signatures(normalised_train, sensors)
        km = KMeans(2, n_init=10, random_state=self.random_state).fit(sig.to_numpy())
        centres = pd.DataFrame(km.cluster_centers_, columns=sensors)
        fan_cluster = int(centres[BYPASS_RATIO].idxmin())
        names = np.where(km.labels_ == fan_cluster, FAN, HPC)
        self.labels_ = pd.Series(names, index=sig.index, name="failure_mode")
        return self


@dataclass
class FailureModeClassifier:
    """Diagnoses the active failure mode from window features of any cycle."""

    features: list[str]
    max_rul_for_training: float = 90.0
    min_confidence: float = 0.6
    model: Pipeline | None = None
    classes_: list[str] = field(default_factory=list)

    def fit(self, train: pd.DataFrame, unit_labels: pd.Series) -> FailureModeClassifier:
        labelled = train.assign(failure_mode=train["unit"].map(unit_labels))
        # Early-life cycles look identical for both modes; learn where wear shows.
        labelled = labelled[labelled["rul"] <= self.max_rul_for_training]
        self.classes_ = sorted(labelled["failure_mode"].unique())
        if len(self.classes_) == 1:
            self.model = None
            return self
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        self.model.fit(labelled[self.features], labelled["failure_mode"])
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.model is None:
            if not self.classes_:
                raise RuntimeError("FailureModeClassifier must be fitted first")
            return pd.DataFrame({self.classes_[0]: np.ones(len(df))}, index=df.index)
        proba = self.model.predict_proba(df[self.features])
        return pd.DataFrame(proba, columns=self.model.classes_, index=df.index)

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Most likely mode, or ``undetermined`` when the evidence is weak."""
        proba = self.predict_proba(df)
        best = proba.idxmax(axis=1)
        return best.where(proba.max(axis=1) >= self.min_confidence, "undetermined")
