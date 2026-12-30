import numpy as np
import pytest

from smart_maintenance.data import labels, loader
from smart_maintenance.features import normalize


@pytest.fixture
def train(raw_dir):
    return labels.add_train_rul(loader.load_split("FD001", "train", raw_dir))


def test_single_regime_standardises(train):
    sensors = ["s_2", "s_3", "s_4"]
    out = normalize.RegimeNormalizer(1).fit_transform(train, sensors)
    assert np.allclose(out[sensors].mean(), 0, atol=1e-9)
    assert np.allclose(out[sensors].std(), 1, atol=1e-6)
    assert (out["regime"] == 0).all()


def test_multi_regime_recovers_operating_conditions(train):
    regime = np.random.default_rng(0).integers(0, 3, len(train))
    shifted = train.copy()
    shifted["setting_1"] = regime * 10.0
    shifted["s_2"] = shifted["s_2"] + regime * 50.0  # regime dominates the level
    out = normalize.RegimeNormalizer(3).fit(shifted, ["s_2"]).transform(shifted)
    assert out["regime"].nunique() == 3
    assert out.groupby("regime")["s_2"].mean().abs().max() < 1e-6


def test_constant_column_does_not_divide_by_zero(train):
    train["s_1"] = 518.67
    out = normalize.RegimeNormalizer(1).fit_transform(train, ["s_1"])
    assert np.isfinite(out["s_1"]).all()


def test_transform_before_fit_raises(train):
    with pytest.raises(RuntimeError):
        normalize.RegimeNormalizer().transform(train)
