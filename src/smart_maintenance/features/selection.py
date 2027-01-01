"""Sensor selection: drop channels that carry no degradation signal."""

from __future__ import annotations

import numpy as np
import pandas as pd

from smart_maintenance.data.loader import SENSOR_COLUMNS


def trend_strength(df: pd.DataFrame, sensors: list[str], target: str = "rul") -> pd.Series:
    """Mean absolute within-engine correlation between each sensor and the target.

    Correlating inside each engine first means a sensor that rises for one
    failure mode and falls for another (e.g. bypass ratio s_15 under HPC vs
    fan degradation) is still recognised as informative instead of cancelling
    out in a pooled correlation.
    """
    per_unit = []
    for _, unit in df.groupby("unit"):
        if unit[target].nunique() > 2:
            corr = unit[sensors].corrwith(unit[target]).abs()
            per_unit.append(corr.fillna(0.0))
    if not per_unit:
        return pd.Series(0.0, index=sensors)
    return pd.concat(per_unit, axis=1).mean(axis=1)


def informative_sensors(
    df: pd.DataFrame,
    min_unique: int = 3,
    min_abs_corr: float = 0.2,
    target: str = "rul",
) -> list[str]:
    """Sensors that vary and (if a target is present) trend with it.

    Run it on regime-normalised data for multi-condition subsets. In FD001 it
    removes the seven flat channels (s_1, s_5, s_6, s_10, s_16, s_18, s_19) and
    keeps the 14 commonly used in the literature.
    """
    keep = [c for c in SENSOR_COLUMNS if df[c].nunique() >= min_unique and df[c].std() > 0]
    if target in df.columns and keep:
        strength = trend_strength(df, keep, target)
        keep = [c for c in keep if np.isfinite(strength[c]) and strength[c] >= min_abs_corr]
    return keep
