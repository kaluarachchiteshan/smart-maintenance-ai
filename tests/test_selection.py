import pytest

from smart_maintenance.data import labels, loader
from smart_maintenance.features import selection


@pytest.fixture
def train(raw_dir):
    return labels.add_train_rul(loader.load_split("FD001", "train", raw_dir))


def test_flat_sensors_are_dropped(train):
    train["s_1"] = 518.67  # constant channel, like the real FD001 s_1
    train["s_5"] = [14.62, 14.63] * (len(train) // 2) + [14.62] * (len(train) % 2)
    sensors = selection.informative_sensors(train)
    assert "s_1" not in sensors
    assert "s_5" not in sensors


def test_degrading_sensors_are_kept(train):
    sensors = selection.informative_sensors(train)
    assert sensors
    assert set(sensors) <= set(loader.SENSOR_COLUMNS)


def test_uncorrelated_sensors_dropped_when_target_present(train):
    rng = __import__("numpy").random.default_rng(1)
    train["s_9"] = rng.normal(size=len(train))
    assert "s_9" not in selection.informative_sensors(train, min_abs_corr=0.2)
    assert "s_9" in selection.informative_sensors(train.drop(columns="rul"))
