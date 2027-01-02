import pandas as pd
import pytest

from smart_maintenance.data.loader import load_split
from smart_maintenance.serving import ModelBundle, risk_level
from smart_maintenance.training import train_subset


@pytest.mark.parametrize(
    ("rul_lower", "expected"),
    [
        (0, "critical"),
        (20, "critical"),
        (21, "high"),
        (50, "high"),
        (99, "medium"),
        (101, "low"),
    ],
)
def test_risk_levels(rul_lower, expected):
    assert risk_level(rul_lower) == expected


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from conftest import write_subset

    raw = tmp_path_factory.mktemp("raw")
    write_subset(raw, n_units=12)
    out = tmp_path_factory.mktemp("models")
    result = train_subset(
        "FD001", models=("linear",), raw_dir=raw, output_dir=out, track=False, n_folds=3
    )
    return result, raw


def test_training_produces_leaderboard_and_registered_champion(trained):
    result, _ = trained
    assert result.best_model == "linear"
    assert {"rmse", "mae", "phm08_score", "coverage", "interval_width"} <= set(result.metrics)
    assert result.promoted
    assert result.bundle_path.exists()


def test_bundle_scores_every_engine_once(trained):
    result, raw = trained
    bundle = ModelBundle.load(result.bundle_path)
    history = load_split("FD001", "test", raw)
    fleet = bundle.predict_fleet(history)
    assert len(fleet) == history["unit"].nunique()
    assert (fleet["rul_lower"] <= fleet["rul_mean"]).all()
    assert (fleet["rul_mean"] <= fleet["rul_upper"]).all()
    assert set(fleet["risk"]) <= {"critical", "high", "medium", "low"}
    assert bundle.version.startswith("rul-fd001:v")
    assert [row["model"] for row in bundle.metadata["leaderboard"]] == ["linear"]


def test_stream_predictor_hook(trained):
    result, raw = trained
    bundle = ModelBundle.load(result.bundle_path)
    one_engine = load_split("FD001", "test", raw).query("unit == 1")
    mean, lower, upper = bundle.predict_interval_for_history(one_engine)
    assert lower <= mean <= upper


def test_unknown_model_rejected(trained):
    _, raw = trained
    with pytest.raises(ValueError, match="Unknown model"):
        train_subset("FD001", models=("svm",), raw_dir=raw, track=False, register=False)


def test_bundle_drift_monitor_is_attached(trained):
    result, raw = trained
    bundle = ModelBundle.load(result.bundle_path)
    test = bundle.featurise(load_split("FD001", "test", raw))
    report = bundle.drift_monitor.check(test)
    assert isinstance(report.features, pd.DataFrame)


def test_cli_predict(trained, tmp_path, monkeypatch, capsys):
    import shutil

    from smart_maintenance.cli import main
    from smart_maintenance.config import get_settings

    result, raw = trained
    shutil.copytree(raw, tmp_path / "raw")
    monkeypatch.setenv("SM_DATA_DIR", str(tmp_path))

    get_settings.cache_clear()
    try:
        assert main(["predict", str(result.bundle_path), "--top", "3"]) == 0
    finally:
        get_settings.cache_clear()
    assert "rul_lower" in capsys.readouterr().out
