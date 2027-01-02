from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from smart_maintenance.stream.messages import COLUMNS, SENSOR_COLUMNS, SETTING_COLUMNS


def make_fleet(lengths: dict[int, int], seed: int = 0) -> pd.DataFrame:
    """Small synthetic C-MAPSS-shaped fleet: one trajectory per unit."""
    rng = np.random.default_rng(seed)
    frames = []
    for unit, length in lengths.items():
        cycles = np.arange(1, length + 1)
        data = {"unit": unit, "cycle": cycles}
        for col in SETTING_COLUMNS:
            data[col] = 0.0
        for i, col in enumerate(SENSOR_COLUMNS):
            data[col] = 100.0 + i + 0.1 * cycles + rng.normal(0, 0.5, size=length)
        data["s_1"] = 518.67  # constant channel, as in the real FD001 data
        frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)[COLUMNS]


class FakeClock:
    def __init__(self, start: datetime | None = None, step: timedelta = timedelta(seconds=1)):
        self.now = start or datetime(2026, 1, 1, tzinfo=UTC)
        self.step = step

    def __call__(self) -> datetime:
        value = self.now
        self.now += self.step
        return value


@pytest.fixture
def fleet() -> pd.DataFrame:
    return make_fleet({1: 30, 2: 40, 3: 25})


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def fleet_factory():
    return make_fleet
