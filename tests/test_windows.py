import numpy as np
import pandas as pd
import pytest

from smart_maintenance.data import loader
from smart_maintenance.features import windows


@pytest.fixture
def train(raw_dir):
    return loader.load_split("FD001", "train", raw_dir)


def test_window_features_have_no_lookahead(train):
    sensors = ["s_2", "s_3"]
    full = windows.add_window_features(train, sensors, windows=(3, 5))
    partial = windows.add_window_features(train[train["unit"] == 1].iloc[:20], sensors, (3, 5))
    cols = [c for c in partial.columns if c.startswith("s_2_")]
    expected = full[full["unit"] == 1].iloc[:20][cols].to_numpy()
    assert np.allclose(partial[cols].to_numpy(), expected)


def test_windows_do_not_cross_engines(train):
    out = windows.add_window_features(train, ["s_2"], windows=(5,))
    first_rows = out.groupby("unit").head(1)
    assert np.allclose(first_rows["s_2_mean5"], first_rows["s_2"])
    assert (first_rows["s_2_std5"] == 0).all()


def test_slope_detects_trend():
    series = pd.Series(np.arange(40, dtype=float) * 2.0)
    assert np.allclose(windows._rolling_slope(series, 10).iloc[1:], 2.0)


def test_feature_columns_listing(train):
    df = windows.add_window_features(train, ["s_2"], windows=(5,))
    cols = windows.feature_columns(df, ["s_2"])
    assert cols[:2] == ["cycle", "s_2"]
    assert {"s_2_mean5", "s_2_std5", "s_2_slope5"} <= set(cols)
