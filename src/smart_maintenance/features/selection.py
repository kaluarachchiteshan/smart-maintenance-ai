"""Sensor selection: drop channels that carry no degradation signal."""

from __future__ import annotations

import pandas as pd

from smart_maintenance.data.loader import SENSOR_COLUMNS


def informative_sensors(
    df: pd.DataFrame,
    min_unique: int = 3,
    min_abs_corr: float = 0.05,
    target: str = "rul",
) -> list[str]:
    """Sensors that vary and (if a target is present) correlate with it.

    Run it on regime-normalised data for multi-condition subsets. In FD001 it
    removes the seven flat channels (s_1, s_5, s_6, s_10, s_16, s_18, s_19) and
    keeps the 14 commonly used in the literature.
    """
    keep = [c for c in SENSOR_COLUMNS if df[c].nunique() >= min_unique and df[c].std() > 0]
    if target in df.columns:
        corr = df[keep].corrwith(df[target]).abs()
        keep = [c for c in keep if corr[c] >= min_abs_corr]
    return keep
