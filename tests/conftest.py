"""Shared fixtures: a tiny synthetic C-MAPSS-format dataset written to disk."""

from __future__ import annotations

import numpy as np
import pytest

from smart_maintenance.data.loader import COLUMNS


def _trajectory(unit: int, length: int, rng: np.random.Generator) -> np.ndarray:
    cycles = np.arange(1, length + 1)
    wear = cycles / length
    rows = np.zeros((length, len(COLUMNS)))
    rows[:, 0] = unit
    rows[:, 1] = cycles
    rows[:, 2:5] = rng.normal(0, 0.001, (length, 3))
    for j in range(21):
        drift = wear * (j % 4) if j % 3 else 0.0  # some sensors degrade, some are flat
        rows[:, 5 + j] = 100 + j + drift + rng.normal(0, 0.05, length)
    return rows


def write_subset(raw_dir, subset="FD001", n_units=6, seed=0):
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    train = np.vstack([_trajectory(u, 60 + 10 * u, rng) for u in range(1, n_units + 1)])
    full = [_trajectory(u, 70 + 5 * u, rng) for u in range(1, n_units + 1)]
    cut = [t[: 30 + u] for u, t in enumerate(full)]
    truth = [len(f) - len(c) for f, c in zip(full, cut, strict=True)]
    np.savetxt(raw_dir / f"train_{subset}.txt", train, fmt="%.4f")
    np.savetxt(raw_dir / f"test_{subset}.txt", np.vstack(cut), fmt="%.4f")
    np.savetxt(raw_dir / f"RUL_{subset}.txt", np.array(truth), fmt="%d")
    return truth


@pytest.fixture
def raw_dir(tmp_path):
    path = tmp_path / "raw"
    write_subset(path)
    return path
