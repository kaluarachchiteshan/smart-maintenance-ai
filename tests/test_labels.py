import pytest

from smart_maintenance.data import labels, loader


def test_train_rul_counts_down_to_zero(raw_dir):
    df = labels.add_train_rul(loader.load_split("FD001", "train", raw_dir), cap=None)
    for _, g in df.groupby("unit"):
        assert g["rul"].iloc[-1] == 0
        assert g["rul"].diff().dropna().eq(-1).all()


def test_train_rul_is_capped(raw_dir):
    df = labels.add_train_rul(loader.load_split("FD001", "train", raw_dir), cap=20)
    assert df["rul"].max() == 20


def test_test_rul_matches_truth_at_last_cycle(raw_dir):
    test = loader.load_split("FD001", "test", raw_dir)
    truth = loader.load_test_truth("FD001", raw_dir)
    last = labels.last_cycles(labels.add_test_rul(test, truth, cap=None))
    assert last.set_index("unit")["rul"].equals(truth.rename_axis("unit"))


def test_test_rul_requires_truth_for_every_unit(raw_dir):
    test = loader.load_split("FD001", "test", raw_dir)
    truth = loader.load_test_truth("FD001", raw_dir).iloc[:-1]
    with pytest.raises(ValueError, match="No ground-truth"):
        labels.add_test_rul(test, truth)


def test_input_not_mutated(raw_dir):
    df = loader.load_split("FD001", "train", raw_dir)
    labels.add_train_rul(df)
    assert "rul" not in df.columns
