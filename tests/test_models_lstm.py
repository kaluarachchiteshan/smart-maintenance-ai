import numpy as np
import pandas as pd
import pytest

from smart_maintenance.features.pipeline import prepare_subset
from smart_maintenance.models.base import RULModel
from smart_maintenance.models.sequence import LSTMRUL, make_windows


def test_make_windows_pads_and_aligns():
    df = pd.DataFrame(
        {
            "unit": [1, 1, 1, 2, 2],
            "cycle": [1, 2, 3, 1, 2],
            "s_2": [1.0, 2.0, 3.0, 10.0, 20.0],
        }
    )
    win = make_windows(df, ["s_2"], window=3)
    assert win.shape == (5, 3, 1)
    assert win[0, :, 0].tolist() == [1.0, 1.0, 1.0]  # left padded with first reading
    assert win[2, :, 0].tolist() == [1.0, 2.0, 3.0]
    assert win[4, :, 0].tolist() == [10.0, 10.0, 20.0]  # never mixes engines


def test_windows_follow_row_order_not_cycle_order():
    df = pd.DataFrame({"unit": [1, 1, 1], "cycle": [3, 1, 2], "s_2": [3.0, 1.0, 2.0]})
    win = make_windows(df, ["s_2"], window=2)
    assert win[0, :, 0].tolist() == [2.0, 3.0]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    from conftest import write_subset

    raw = tmp_path_factory.mktemp("raw")
    write_subset(raw, n_units=8)
    return prepare_subset("FD001", raw_dir=raw, windows=(3,))


def test_lstm_uses_raw_sensors_only(data):
    model = LSTMRUL(data.features)
    assert model.features
    assert all(f.startswith("s_") and f.count("_") == 1 for f in model.features)


def test_lstm_trains_predicts_and_persists(tmp_path, data):
    model = LSTMRUL(data.features, window=5, hidden=8, layers=1, epochs=3, patience=2)
    model.fit(data.train)
    assert 1 <= len(model.history) <= 3
    pred = model.predict(data.test)
    assert pred.shape == (len(data.test),)
    assert pred.min() >= 0 and pred.max() <= 125
    loaded = RULModel.load(model.save(tmp_path / "lstm.joblib"))
    assert np.allclose(loaded.predict(data.test), pred, atol=1e-5)


def test_predict_before_fit_raises(data):
    with pytest.raises(RuntimeError):
        LSTMRUL(data.features).predict(data.test)
