import pytest

from smart_maintenance.data.loader import load_split
from smart_maintenance.stream import model_predictor
from smart_maintenance.training import train_subset


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory):
    from conftest import write_subset

    raw = tmp_path_factory.mktemp("raw")
    write_subset(raw, n_units=10)
    out = tmp_path_factory.mktemp("models")
    train_subset("FD001", models=("linear",), raw_dir=raw, output_dir=out, track=False, n_folds=3)
    return out, raw


def test_champion_predictor_scores_history(models_dir):
    out, raw = models_dir
    bundle = model_predictor.load_champion("FD001", out)
    predict = model_predictor.bundle_predictor(bundle)
    history = load_split("FD001", "test", raw).query("unit == 2").drop(columns="unit")
    mean, lower, upper = predict(history)
    assert 0 <= lower <= mean <= upper


def test_missing_champion_has_helpful_error(tmp_path):
    with pytest.raises(RuntimeError, match="smart-maintenance train"):
        model_predictor.load_champion("FD002", tmp_path)
