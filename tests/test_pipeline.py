import numpy as np
import pytest

from smart_maintenance.data import loader
from smart_maintenance.features.pipeline import FeaturePipeline, prepare_subset


def test_prepare_subset_produces_aligned_features(raw_dir):
    data = prepare_subset("FD001", raw_dir=raw_dir, windows=(3, 5))
    assert data.features
    assert set(data.features) <= set(data.train.columns)
    assert set(data.features) <= set(data.test.columns)
    assert np.isfinite(data.train[data.features].to_numpy()).all()
    assert data.train["rul"].max() <= 125


def test_regimes_follow_subset_metadata():
    assert FeaturePipeline.for_subset("FD001").n_regimes == 1
    assert FeaturePipeline.for_subset("fd004").n_regimes == 6


def test_transform_requires_fit(raw_dir):
    with pytest.raises(RuntimeError):
        FeaturePipeline().transform(loader.load_split("FD001", "test", raw_dir))
