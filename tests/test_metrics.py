import math

import pytest

from smart_maintenance.models import metrics


def test_rmse_and_mae():
    assert metrics.rmse([0, 0], [3, 4]) == pytest.approx(math.sqrt(12.5))
    assert metrics.mae([0, 0], [3, -4]) == pytest.approx(3.5)


def test_phm08_penalises_late_more_than_early():
    early = metrics.phm08_score([50], [40])
    late = metrics.phm08_score([50], [60])
    assert late > early > 0
    assert early == pytest.approx(math.exp(10 / 13) - 1)
    assert late == pytest.approx(math.exp(1) - 1)


def test_perfect_prediction_scores_zero():
    assert metrics.regression_report([10, 20], [10, 20]) == {
        "rmse": 0.0,
        "mae": 0.0,
        "phm08_score": 0.0,
    }


def test_interval_metrics():
    assert metrics.interval_coverage([1, 5, 9], [0, 0, 0], [2, 6, 8]) == pytest.approx(2 / 3)
    assert metrics.mean_interval_width([0, 2], [4, 4]) == pytest.approx(3.0)
