import numpy as np
import pandas as pd
import pytest

from smart_maintenance.explain.shap_explainer import RULExplainer, describe, sensor_of
from smart_maintenance.models.gbm import XGBoostRUL


def test_sensor_of_maps_derived_features():
    assert sensor_of("s_11_mean15") == "s_11"
    assert sensor_of("s_3") == "s_3"
    assert sensor_of("cycle") == "cycle"


def test_describe_uses_physical_names():
    assert describe("s_11") == "HPC outlet static pressure (Ps30)"
    assert describe("cycle") == "Engine age (cycles)"


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    n = 600
    wear = rng.uniform(0, 1, n)
    df = pd.DataFrame(
        {
            "s_11": wear + rng.normal(0, 0.05, n),
            "s_11_mean5": wear + rng.normal(0, 0.05, n),
            "s_2": rng.normal(0, 1, n),  # irrelevant
        }
    )
    df["rul"] = 125 * (1 - wear)
    features = ["s_11", "s_11_mean5", "s_2"]
    model = XGBoostRUL(features, n_estimators=80).fit(df)
    return RULExplainer(model, features, background=df), df


def test_shap_values_sum_to_prediction(fitted):
    explainer, df = fitted
    rows = df.head(5)
    values = explainer.shap_values(rows)
    raw = explainer._explainer.model.predict(rows[explainer.features])
    assert np.allclose(values.sum(axis=1) + explainer.expected_value, raw, atol=1e-2)


def test_contributions_aggregate_per_sensor(fitted):
    explainer, df = fitted
    contrib = explainer.sensor_contributions(df.head(3))
    assert set(contrib.columns) == {"s_11", "s_2"}


def test_top_factor_of_worn_engine_is_the_degrading_sensor(fitted):
    explainer, df = fitted
    worn = df.loc[[df["rul"].idxmin()]]
    factors = explainer.top_factors(worn, n=2)
    assert factors[0].sensor == "s_11"
    assert factors[0].contribution < 0
    assert factors[0].as_tuple()[0] == "HPC outlet static pressure (Ps30)"


def test_global_importance_ranks_signal_above_noise(fitted):
    explainer, df = fitted
    assert explainer.global_importance(df).index[0] == "s_11"
