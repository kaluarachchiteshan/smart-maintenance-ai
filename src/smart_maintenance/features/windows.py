"""Per-engine temporal features for tabular models.

Each cycle is described by its current (normalised) sensor values plus rolling
statistics over the trailing window and the local degradation slope, all
computed strictly from past cycles of the same engine (no look-ahead leakage).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rolling_slope(values: pd.Series, window: int) -> pd.Series:
    x = np.arange(window, dtype=float)
    x -= x.mean()
    denom = (x**2).sum()

    def slope(y: np.ndarray) -> float:
        if len(y) < window:
            xs = np.arange(len(y), dtype=float)
            xs -= xs.mean()
            d = (xs**2).sum()
            return float((xs * (y - y.mean())).sum() / d) if d else 0.0
        return float((x * (y - y.mean())).sum() / denom)

    return values.rolling(window, min_periods=1).apply(slope, raw=True)


def add_window_features(
    df: pd.DataFrame, sensors: list[str], windows: tuple[int, ...] = (5, 15, 30)
) -> pd.DataFrame:
    """Add rolling mean/std for each window and a slope over the longest window."""
    out = df.sort_values(["unit", "cycle"]).copy()
    grouped = out.groupby("unit", sort=False)
    new: dict[str, pd.Series] = {}
    for w in windows:
        for s in sensors:
            roll = grouped[s].rolling(w, min_periods=1)
            new[f"{s}_mean{w}"] = roll.mean().reset_index(level=0, drop=True)
            new[f"{s}_std{w}"] = roll.std().reset_index(level=0, drop=True).fillna(0.0)
    longest = max(windows)
    for s in sensors:
        new[f"{s}_slope{longest}"] = grouped[s].transform(lambda v: _rolling_slope(v, longest))
    return pd.concat([out, pd.DataFrame(new, index=out.index)], axis=1)


def feature_columns(df: pd.DataFrame, sensors: list[str]) -> list[str]:
    """All model input columns: raw sensors, cycle count and derived features."""
    derived = [c for c in df.columns if any(c.startswith(f"{s}_") for s in sensors)]
    return ["cycle", *sensors, *derived]
