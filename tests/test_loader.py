import pytest

from smart_maintenance.data import loader


def test_load_train_has_expected_schema(raw_dir):
    df = loader.load_split("FD001", "train", raw_dir)
    assert list(df.columns) == loader.COLUMNS
    assert df["unit"].nunique() == 6
    assert df.groupby("unit")["cycle"].min().eq(1).all()


def test_load_test_truth_indexed_by_unit(raw_dir):
    truth = loader.load_test_truth("fd001", raw_dir)
    test = loader.load_split("FD001", "test", raw_dir)
    assert list(truth.index) == sorted(test["unit"].unique())
    assert (truth > 0).all()


def test_unknown_subset_rejected(raw_dir):
    with pytest.raises(ValueError, match="Unknown subset"):
        loader.load_split("FD009", "train", raw_dir)


def test_missing_file_has_helpful_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download-data"):
        loader.load_split("FD002", "train", tmp_path)


def test_every_sensor_is_described():
    assert set(loader.SENSOR_DESCRIPTIONS) == set(loader.SENSOR_COLUMNS)
