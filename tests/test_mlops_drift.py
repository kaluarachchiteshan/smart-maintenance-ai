import numpy as np
import pandas as pd
import pytest

from smart_maintenance.mlops import drift


def test_psi_zero_for_identical_distributions():
    x = np.random.default_rng(0).normal(size=5000)
    assert drift.psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_with_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=5000)
    small = drift.psi(ref, rng.normal(0.1, 1, 5000))
    large = drift.psi(ref, rng.normal(1.0, 1, 5000))
    assert small < drift.PSI_WARN < drift.PSI_ALERT < large


def test_ks_statistic_bounds():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=2000)
    assert drift.ks_statistic(ref, ref) == pytest.approx(0.0)
    assert drift.ks_statistic(ref, ref + 100) == pytest.approx(1.0)


def test_constant_reference_is_stable():
    assert drift.psi(np.ones(100), np.ones(50)) == 0.0


def test_monitor_flags_only_shifted_feature():
    rng = np.random.default_rng(3)
    ref = pd.DataFrame({"s_2": rng.normal(size=3000), "s_3": rng.normal(size=3000)})
    cur = pd.DataFrame({"s_2": rng.normal(size=1000), "s_3": rng.normal(2, 1, 1000)})
    report = drift.DriftMonitor(["s_2", "s_3"]).fit(ref).check(cur)
    assert report.status == "alert"
    assert report.drifted == ["s_3"]
    assert "s_3" in report.summary()


def test_monitor_requires_fit():
    with pytest.raises(RuntimeError):
        drift.DriftMonitor(["a"]).check(pd.DataFrame({"a": [1.0]}))
