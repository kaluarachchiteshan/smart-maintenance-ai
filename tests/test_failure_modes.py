import numpy as np
import pandas as pd
import pytest

from smart_maintenance.models.failure_modes import (
    FAN,
    HPC,
    FailureModeClassifier,
    FailureModeLabeler,
    degradation_signatures,
)


def _fleet(n_units=20, length=120, seed=0):
    """Two fault modes: HPC raises s_3 and s_15; fan raises s_3, lowers s_15."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, n_units + 1):
        mode = FAN if unit % 2 == 0 else HPC
        wear = np.linspace(0, 1, length) ** 2
        s15_dir = -1.0 if mode == FAN else 1.0
        for i in range(length):
            rows.append(
                {
                    "unit": unit,
                    "cycle": i + 1,
                    "rul": min(length - 1 - i, 125),
                    "s_3": 3 * wear[i] + rng.normal(0, 0.1),
                    "s_15": s15_dir * 3 * wear[i] + rng.normal(0, 0.1),
                    "mode": mode,
                }
            )
    return pd.DataFrame(rows)


def test_signatures_capture_end_of_life_change():
    df = _fleet(4)
    sig = degradation_signatures(df, ["s_3", "s_15"])
    assert (sig["s_3"] > 2).all()
    assert (np.sign(sig["s_15"]).to_numpy() == [1, -1, 1, -1]).all()


def test_labeler_names_clusters_physically():
    df = _fleet()
    labels = FailureModeLabeler(2).fit(df, ["s_3", "s_15"]).labels_
    truth = df.groupby("unit")["mode"].first()
    assert (labels == truth).all()


def test_single_mode_subset_is_hpc():
    labels = FailureModeLabeler(1).fit(_fleet(4), ["s_3", "s_15"]).labels_
    assert set(labels) == {HPC}


def test_labeler_requires_bypass_ratio():
    with pytest.raises(ValueError, match="s_15"):
        FailureModeLabeler(2).fit(_fleet(4), ["s_3"])


def test_classifier_diagnoses_partial_trajectories():
    train, test = _fleet(20, seed=1), _fleet(10, seed=2)
    labels = train.groupby("unit")["mode"].first()
    clf = FailureModeClassifier(["s_3", "s_15"]).fit(train, labels)
    late = test[test["rul"] == 10]
    assert (clf.predict(late).to_numpy() == late["mode"].to_numpy()).all()


def test_classifier_abstains_on_healthy_engines():
    train = _fleet(20, seed=1)
    clf = FailureModeClassifier(["s_3", "s_15"], min_confidence=0.9)
    clf.fit(train, train.groupby("unit")["mode"].first())
    healthy = train[train["cycle"] == 1]
    assert (clf.predict(healthy) == "undetermined").mean() > 0.5


def test_single_class_classifier_is_constant():
    train = _fleet(6)
    clf = FailureModeClassifier(["s_3", "s_15"]).fit(train, pd.Series(HPC, index=range(1, 7)))
    assert set(clf.predict(train)) == {HPC}


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        FailureModeClassifier(["s_3"]).predict_proba(_fleet(2))
