import numpy as np
import pandas as pd
import pytest

from smart_maintenance.models.base import RULModel
from smart_maintenance.models.metrics import interval_coverage
from smart_maintenance.models.uncertainty import ConformalRUL, engine_folds, split_units


class NoisyOracle(RULModel):
    """Predicts the truth plus noise that grows with RUL (like real models)."""

    name = "oracle"

    def __init__(self, seed=0):
        super().__init__(["rul"], rul_cap=1000)
        self.rng = np.random.default_rng(seed)

    def fit(self, train, target="rul"):
        return self

    def _predict(self, df):
        truth = df["rul"].to_numpy(float)
        return truth + self.rng.normal(0, 2 + 0.1 * truth)


def _frame(n, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"rul": rng.uniform(0, 125, n)})


def test_split_units_is_disjoint_and_deterministic():
    fit_a, cal_a = split_units(range(1, 101))
    _, cal_b = split_units(range(1, 101))
    assert set(fit_a).isdisjoint(cal_a)
    assert len(cal_a) == 20
    assert np.array_equal(cal_a, cal_b)


@pytest.mark.parametrize("confidence", [0.8, 0.9])
def test_coverage_close_to_target(confidence):
    conformal = ConformalRUL(NoisyOracle(1), confidence=confidence).calibrate(_frame(4000, 1))
    test = _frame(4000, 2)
    pred = conformal.predict_interval(test)
    coverage = interval_coverage(test["rul"], pred.lower, pred.upper)
    assert abs(coverage - confidence) < 0.03


def test_intervals_are_narrower_near_failure():
    conformal = ConformalRUL(NoisyOracle(3)).calibrate(_frame(4000, 3))
    pred = conformal.predict_interval(pd.DataFrame({"rul": [10.0] * 200 + [110.0] * 200}))
    width = pred.upper - pred.lower
    assert width[:200].mean() < width[200:].mean()


def test_bounds_ordered_and_non_negative():
    conformal = ConformalRUL(NoisyOracle(4)).calibrate(_frame(2000, 4))
    pred = conformal.predict_interval(_frame(500, 5))
    assert (pred.lower >= 0).all()
    assert (pred.lower <= pred.mean).all() and (pred.mean <= pred.upper).all()
    assert list(pred.to_frame().columns) == ["rul_mean", "rul_lower", "rul_upper"]


def test_predict_before_calibrate_raises():
    with pytest.raises(RuntimeError):
        ConformalRUL(NoisyOracle()).predict_interval(_frame(5, 0))


def test_engine_folds_partition_units():
    folds = engine_folds(range(1, 23), n_folds=5)
    assert len(folds) == 5
    merged = np.concatenate(folds)
    assert sorted(merged) == list(range(1, 23))


def test_calibrate_from_residuals_matches_split_calibration():
    model = NoisyOracle(7)
    cal = _frame(3000, 7)
    pred = model.predict(cal)
    a = ConformalRUL(model).calibrate_residuals(pred, cal["rul"].to_numpy() - pred)
    assert set(a.quantiles_) == {0, 1, 2, 3, 4}
    assert all(lo < 0 < hi for lo, hi in a.quantiles_.values())
