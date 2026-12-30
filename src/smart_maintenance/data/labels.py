"""Remaining Useful Life (RUL) target construction.

Training engines run to failure, so the RUL of a cycle is the number of cycles
left until the last recorded one. Test engines stop early; their RUL is the
ground-truth value at the last cycle plus the cycles still to come.

Degradation is not observable while an engine is healthy, so the target is
commonly clipped to a maximum (a *piecewise-linear* RUL, Heimes 2008).
"""

from __future__ import annotations

import pandas as pd

DEFAULT_RUL_CAP = 125


def add_train_rul(df: pd.DataFrame, cap: int | None = DEFAULT_RUL_CAP) -> pd.DataFrame:
    """Return a copy of run-to-failure trajectories with an ``rul`` column."""
    out = df.copy()
    last = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = last - out["cycle"]
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=cap)
    return out


def add_test_rul(
    df: pd.DataFrame, truth: pd.Series, cap: int | None = DEFAULT_RUL_CAP
) -> pd.DataFrame:
    """Return a copy of truncated test trajectories with an ``rul`` column."""
    missing = set(df["unit"].unique()) - set(truth.index)
    if missing:
        raise ValueError(f"No ground-truth RUL for units {sorted(missing)}")
    out = df.copy()
    last = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = out["unit"].map(truth) + (last - out["cycle"])
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=cap)
    return out


def last_cycles(df: pd.DataFrame) -> pd.DataFrame:
    """The final observed cycle of every unit (what test evaluation scores)."""
    idx = df.groupby("unit")["cycle"].idxmax()
    return df.loc[idx].reset_index(drop=True)
