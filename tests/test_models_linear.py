import numpy as np
import pytest

from smart_maintenance.data.labels import last_cycles
from smart_maintenance.features.pipeline import prepare_subset
from smart_maintenance.models.base import RULModel
from smart_maintenance.models.linear import LinearRUL
from smart_maintenance.models.metrics import rmse


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    from conftest import write_subset

    raw = tmp_path_factory.mktemp("raw")
    write_subset(raw, n_units=10)
    return prepare_subset("FD001", raw_dir=raw, windows=(3, 5))


def test_linear_learns_and_clips(data):
    model = LinearRUL(data.features).fit(data.train)
    pred = model.predict(data.train)
    assert pred.min() >= 0 and pred.max() <= 125
    naive = rmse(data.train["rul"], np.full(len(pred), data.train["rul"].mean()))
    assert rmse(data.train["rul"], pred) < naive


def test_model_roundtrip(tmp_path, data):
    model = LinearRUL(data.features).fit(data.train)
    loaded = RULModel.load(model.save(tmp_path / "m.joblib"))
    test = last_cycles(data.test)
    assert np.allclose(loaded.predict(test), model.predict(test))
