"""Replay C-MAPSS trajectories as live plant-floor telemetry.

Each engine becomes an asset (``ENG-007``) that reports one frame per
operating cycle. A *tick* advances every engine by one cycle; the speed is
expressed in ticks (cycles) per second. To look like a real fleet rather than
a lock-step replay, engines start at random points in their life, and the
feed can carry Gaussian sensor noise, lost frames, spikes and duplicate
deliveries. All randomness comes from one seeded generator, so a run is
reproducible end to end.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smart_maintenance.stream.messages import (
    SENSOR_COLUMNS,
    SETTING_COLUMNS,
    TelemetryMessage,
    TopicKind,
    TopicNamespace,
    asset_code_for_unit,
    build_topic,
)
from smart_maintenance.stream.transport import Transport

__all__ = ["FleetSimulator", "SimulatorConfig", "SimulatorStats"]

log = logging.getLogger(__name__)

Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class SimulatorConfig:
    cycles_per_second: float = 10.0
    """Ticks per second; ``0`` replays as fast as possible."""
    seed: int = 42
    random_start: bool = True
    max_start_fraction: float = 0.5
    """Upper bound of the random start offset, as a fraction of each trajectory."""
    noise_std: float = 0.0
    """Gaussian noise, as a multiple of each sensor's fleet-wide standard deviation."""
    drop_rate: float = 0.0
    """Probability that a frame is lost on the way to the broker."""
    outlier_rate: float = 0.0
    """Probability that a frame carries a spike on one random sensor."""
    outlier_scale: float = 8.0
    """Spike size in standard deviations of the affected sensor."""
    duplicate_rate: float = 0.0
    """Probability that a delivered frame is sent twice (QoS 1 redelivery)."""
    qos: int = 0
    decimals: int | None = 4

    def __post_init__(self) -> None:
        if self.cycles_per_second < 0:
            raise ValueError("cycles_per_second must be >= 0")
        for name in ("max_start_fraction", "drop_rate", "outlier_rate", "duplicate_rate"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1], got {value}")
        if self.noise_std < 0 or self.outlier_scale < 0:
            raise ValueError("noise_std and outlier_scale must be >= 0")
        if self.qos not in (0, 1, 2):
            raise ValueError("qos must be 0, 1 or 2")


@dataclass
class SimulatorStats:
    ticks: int = 0
    published: int = 0
    dropped: int = 0
    outliers: int = 0
    duplicates: int = 0
    finished_assets: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


@dataclass
class _Engine:
    unit: int
    asset_code: str
    rows: np.ndarray  # (cycles, 2 + settings + sensors) in C-MAPSS order
    position: int = 0
    finished: bool = field(default=False)

    @property
    def remaining(self) -> int:
        return len(self.rows) - self.position


_VALUE_COLUMNS = [*SETTING_COLUMNS, *SENSOR_COLUMNS]


class FleetSimulator:
    """Publishes one :class:`TelemetryMessage` per engine per tick via a transport."""

    def __init__(
        self,
        data: pd.DataFrame,
        transport: Transport,
        config: SimulatorConfig | None = None,
        *,
        namespace: TopicNamespace | None = None,
        units: Iterable[int] | None = None,
        clock: Clock | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        missing = {"unit", "cycle", *SENSOR_COLUMNS} - set(data.columns)
        if missing:
            raise ValueError(f"data is missing C-MAPSS columns: {sorted(missing)}")
        self.transport = transport
        self.config = config or SimulatorConfig()
        self.namespace = namespace or TopicNamespace()
        self.clock = clock or _utc_now
        self._sleep = sleep
        self._stop = threading.Event()
        self._rng = np.random.default_rng(self.config.seed)
        self.stats = SimulatorStats()

        frame = data.copy()
        for col in SETTING_COLUMNS:
            if col not in frame.columns:
                frame[col] = 0.0
        if units is not None:
            frame = frame[frame["unit"].isin(set(units))]
        if frame.empty:
            raise ValueError("no trajectories to replay")
        frame = frame.sort_values(["unit", "cycle"])
        self._sensor_std = frame[SENSOR_COLUMNS].std(ddof=0).fillna(0.0).to_numpy()

        self.engines: list[_Engine] = []
        for unit, group in frame.groupby("unit", sort=True):
            rows = group[["unit", "cycle", *_VALUE_COLUMNS]].to_numpy(dtype=float)
            engine = _Engine(int(unit), asset_code_for_unit(int(unit)), rows)
            if self.config.random_start and len(rows) > 1:
                max_offset = int((len(rows) - 1) * self.config.max_start_fraction)
                engine.position = int(self._rng.integers(0, max_offset + 1))
            self.engines.append(engine)

    @classmethod
    def from_cmapss(
        cls,
        transport: Transport,
        subset: str = "FD001",
        split: str = "test",
        raw_dir: Path | None = None,
        **kwargs: Any,
    ) -> FleetSimulator:
        """Replay a C-MAPSS split from ``data/raw`` (see ``smart-maintenance download-data``)."""
        from smart_maintenance.data.loader import load_split

        return cls(load_split(subset, split, raw_dir=raw_dir), transport, **kwargs)

    @property
    def asset_codes(self) -> list[str]:
        return [e.asset_code for e in self.engines]

    @property
    def start_cycles(self) -> dict[str, int]:
        """Cycle number each asset (re)starts reporting from."""
        return {e.asset_code: int(e.rows[e.position, 1]) for e in self.engines if not e.finished}

    @property
    def finished(self) -> bool:
        return all(e.remaining <= 0 for e in self.engines)

    def stop(self) -> None:
        """Ask a running :meth:`run` loop to return after the current tick."""
        self._stop.set()

    def _frame(self, engine: _Engine, timestamp: datetime) -> TelemetryMessage:
        cfg = self.config
        row = engine.rows[engine.position]
        values = row[2:].copy()
        sensors = values[len(SETTING_COLUMNS) :]
        if cfg.noise_std > 0:
            sensors += (
                self._rng.normal(0.0, 1.0, size=sensors.shape) * cfg.noise_std * self._sensor_std
            )
        if cfg.outlier_rate > 0 and self._rng.random() < cfg.outlier_rate:
            idx = int(self._rng.integers(0, len(sensors)))
            scale = self._sensor_std[idx] or max(abs(sensors[idx]) * 0.01, 1e-3)
            sensors[idx] += float(self._rng.choice([-1.0, 1.0])) * cfg.outlier_scale * scale
            self.stats.outliers += 1
        if cfg.decimals is not None:
            values = np.round(values, cfg.decimals)
        n_set = len(SETTING_COLUMNS)
        return TelemetryMessage(
            asset_code=engine.asset_code,
            unit_id=engine.unit,
            cycle=int(row[1]),
            timestamp=timestamp,
            settings={c: float(v) for c, v in zip(SETTING_COLUMNS, values[:n_set], strict=True)},
            sensors={c: float(v) for c, v in zip(SENSOR_COLUMNS, values[n_set:], strict=True)},
        )

    def _tick(self, budget: int | None) -> list[TelemetryMessage]:
        cfg = self.config
        sent: list[TelemetryMessage] = []
        now = self.clock()
        for engine in self.engines:
            if budget is not None and len(sent) >= budget:
                break
            if engine.remaining <= 0:
                continue
            message = self._frame(engine, now)
            engine.position += 1
            if engine.remaining <= 0:
                engine.finished = True
                self.stats.finished_assets += 1
            if cfg.drop_rate > 0 and self._rng.random() < cfg.drop_rate:
                self.stats.dropped += 1
                continue
            topic = build_topic(engine.asset_code, TopicKind.TELEMETRY, self.namespace)
            payload = message.to_json()
            self.transport.publish(topic, payload, qos=cfg.qos)
            self.stats.published += 1
            sent.append(message)
            if cfg.duplicate_rate > 0 and self._rng.random() < cfg.duplicate_rate:
                self.transport.publish(topic, payload, qos=cfg.qos)
                self.stats.duplicates += 1
        self.stats.ticks += 1
        return sent

    def step(self) -> list[TelemetryMessage]:
        """Advance every active engine by one cycle; returns the frames delivered."""
        return self._tick(None)

    def run(self, max_messages: int | None = None, max_ticks: int | None = None) -> SimulatorStats:
        """Replay until the fleet is exhausted, a limit is hit or :meth:`stop` is called."""
        self._stop.clear()
        interval = 1.0 / self.config.cycles_per_second if self.config.cycles_per_second else 0.0
        start_published = self.stats.published
        ticks = 0
        log.info(
            "replaying %d assets at %.2f cycles/s", len(self.engines), self.config.cycles_per_second
        )
        while not self._stop.is_set() and not self.finished:
            budget = (
                None
                if max_messages is None
                else max_messages - (self.stats.published - start_published)
            )
            if budget is not None and budget <= 0:
                break
            started = time.monotonic()
            self._tick(budget)
            ticks += 1
            if max_ticks is not None and ticks >= max_ticks:
                break
            if interval:
                self._sleep(max(0.0, interval - (time.monotonic() - started)))
        log.info("simulator stopped: %s", self.stats.as_dict())
        return self.stats
