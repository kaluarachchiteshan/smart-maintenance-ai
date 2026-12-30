"""End-to-end feature pipeline shared by training, evaluation and serving."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from smart_maintenance.data.labels import DEFAULT_RUL_CAP, add_test_rul, add_train_rul
from smart_maintenance.data.loader import (
    SENSOR_COLUMNS,
    SUBSET_INFO,
    load_split,
    load_test_truth,
)
from smart_maintenance.features.normalize import RegimeNormalizer
from smart_maintenance.features.selection import informative_sensors
from smart_maintenance.features.windows import add_window_features, feature_columns


@dataclass
class FeaturePipeline:
    """Fit on training trajectories; apply identically to any new trajectories."""

    n_regimes: int = 1
    windows: tuple[int, ...] = (5, 15, 30)
    sensors: list[str] = field(default_factory=list)
    features: list[str] = field(default_factory=list)
    normalizer: RegimeNormalizer | None = None

    @classmethod
    def for_subset(cls, subset: str, **kwargs) -> FeaturePipeline:
        return cls(n_regimes=SUBSET_INFO[subset.upper()]["operating_conditions"], **kwargs)

    def fit(self, train: pd.DataFrame) -> FeaturePipeline:
        self.normalizer = RegimeNormalizer(self.n_regimes).fit(train, SENSOR_COLUMNS)
        normalised = self.normalizer.transform(train)
        self.sensors = informative_sensors(normalised)
        enriched = add_window_features(normalised, self.sensors, self.windows)
        self.features = feature_columns(enriched, self.sensors)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.normalizer is None:
            raise RuntimeError("FeaturePipeline must be fitted first")
        normalised = self.normalizer.transform(df)
        return add_window_features(normalised, self.sensors, self.windows)


@dataclass
class PreparedData:
    subset: str
    pipeline: FeaturePipeline
    train: pd.DataFrame
    test: pd.DataFrame

    @property
    def features(self) -> list[str]:
        return self.pipeline.features


def prepare_subset(subset: str, raw_dir=None, rul_cap: int | None = DEFAULT_RUL_CAP, **kwargs):
    """Load, label and featurise one C-MAPSS subset."""
    train = add_train_rul(load_split(subset, "train", raw_dir), cap=rul_cap)
    test = add_test_rul(
        load_split(subset, "test", raw_dir),
        load_test_truth(subset, raw_dir),
        cap=rul_cap,
    )
    pipeline = FeaturePipeline.for_subset(subset, **kwargs).fit(train)
    return PreparedData(
        subset.upper(), pipeline, pipeline.transform(train), pipeline.transform(test)
    )
