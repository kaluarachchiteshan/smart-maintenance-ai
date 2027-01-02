"""Stream processor: telemetry in, RUL predictions and risk alerts out.

For every asset the processor keeps a bounded rolling window of recent cycles
in C-MAPSS column layout. Incoming frames are validated (schema, topic/asset
consistency, ordering, duplicates) before they reach the window, because
in a plant a stuck gateway or a QoS 1 redelivery is routine, not exceptional.
Every ``predict_every`` accepted cycles the window is handed to a pluggable
predictor, the lower RUL bound is mapped to a risk band and the result is
published under the asset's ``prediction`` topic. When an asset moves to a
more urgent band an :class:`AlertMessage` is published as well.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from pydantic import ValidationError

from smart_maintenance.stream.messages import (
    COLUMNS,
    AlertMessage,
    PredictionMessage,
    RiskLevel,
    TelemetryMessage,
    TopicKind,
    TopicNamespace,
    build_topic,
    parse_topic,
    topic_filter,
)
from smart_maintenance.stream.transport import Transport

__all__ = [
    "Predictor",
    "ProcessorConfig",
    "ProcessorMetrics",
    "RiskThresholds",
    "StreamProcessor",
    "naive_life_predictor",
]

log = logging.getLogger(__name__)

Predictor = Callable[[pd.DataFrame], tuple[float, float, float]]
"""``history -> (rul_mean, rul_lower, rul_upper)`` in cycles; history is oldest-first."""


def naive_life_predictor(expected_life: float = 206.0, spread: float = 0.3) -> Predictor:
    """Placeholder predictor that assumes every engine lives ``expected_life`` cycles.

    It only exists so the pipeline can run end to end before a trained model is
    plugged in; 206 cycles is the mean FD001 training life.
    """

    def predict(history: pd.DataFrame) -> tuple[float, float, float]:
        mean = max(0.0, expected_life - float(history["cycle"].iloc[-1]))
        return mean, mean * (1 - spread), mean * (1 + spread)

    return predict


@dataclass(frozen=True)
class RiskThresholds:
    """Upper bounds (inclusive, in cycles of ``rul_lower``) for each risk band."""

    critical: float = 20.0
    high: float = 50.0
    medium: float = 100.0

    def __post_init__(self) -> None:
        if not 0 <= self.critical <= self.high <= self.medium:
            raise ValueError("expected 0 <= critical <= high <= medium")

    def classify(self, rul_lower: float) -> RiskLevel:
        if rul_lower <= self.critical:
            return RiskLevel.CRITICAL
        if rul_lower <= self.high:
            return RiskLevel.HIGH
        if rul_lower <= self.medium:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW


@dataclass(frozen=True)
class ProcessorConfig:
    window: int = 50
    """Cycles kept per asset (the predictor sees at most this many)."""
    predict_every: int = 5
    """Run the predictor after this many newly accepted cycles."""
    min_history: int = 1
    """Do not predict before an asset has this many cycles buffered."""
    thresholds: RiskThresholds = field(default_factory=RiskThresholds)
    alert_min_level: RiskLevel = RiskLevel.MEDIUM
    """Escalations below this band are not alerted."""
    model_version: str = "unversioned"
    subscribe_filter: str = field(default_factory=lambda: topic_filter(TopicKind.TELEMETRY))
    qos: int = 1

    def __post_init__(self) -> None:
        if self.window < 1 or self.predict_every < 1:
            raise ValueError("window and predict_every must be >= 1")
        if not 1 <= self.min_history <= self.window:
            raise ValueError("min_history must be within [1, window]")


class _LatencyStats:
    def __init__(self) -> None:
        self.count = 0
        self.total = 0.0
        self.max = 0.0
        self.last = 0.0

    def add(self, value_ms: float) -> None:
        self.count += 1
        self.total += value_ms
        self.last = value_ms
        self.max = max(self.max, value_ms)

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else 0.0

    def as_dict(self) -> dict[str, float]:
        return {"last_ms": self.last, "mean_ms": self.mean, "max_ms": self.max}


@dataclass
class ProcessorMetrics:
    received: int = 0
    accepted: int = 0
    rejected: Counter[str] = field(default_factory=Counter)
    predictions: int = 0
    alerts: int = 0
    predictor_errors: int = 0
    inference_latency: _LatencyStats = field(default_factory=_LatencyStats)
    """Wall time of predictor + publish, per prediction."""
    end_to_end_latency: _LatencyStats = field(default_factory=_LatencyStats)
    """Telemetry timestamp to prediction publish, per prediction."""

    @property
    def rejected_total(self) -> int:
        return sum(self.rejected.values())

    def snapshot(self) -> dict[str, Any]:
        return {
            "received": self.received,
            "accepted": self.accepted,
            "rejected": self.rejected_total,
            "rejected_by_reason": dict(self.rejected),
            "predictions": self.predictions,
            "alerts": self.alerts,
            "predictor_errors": self.predictor_errors,
            "inference_latency": self.inference_latency.as_dict(),
            "end_to_end_latency": self.end_to_end_latency.as_dict(),
        }


@dataclass
class _AssetState:
    buffer: deque[dict[str, float | int]]
    unit_id: int
    last_cycle: int = 0
    since_prediction: int = 0
    risk: RiskLevel | None = None
    last_prediction: PredictionMessage | None = None


class StreamProcessor:
    """Subscribes to telemetry, buffers per asset and publishes predictions/alerts."""

    def __init__(
        self,
        transport: Transport,
        predictor: Predictor,
        config: ProcessorConfig | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.transport = transport
        self.predictor = predictor
        self.config = config or ProcessorConfig()
        self.clock = clock or (lambda: datetime.now(UTC))
        self.metrics = ProcessorMetrics()
        self._assets: dict[str, _AssetState] = {}
        self._lock = threading.RLock()

    def start(self) -> None:
        self.transport.subscribe(self.config.subscribe_filter, self.handle_message, self.config.qos)

    @property
    def assets(self) -> list[str]:
        with self._lock:
            return sorted(self._assets)

    def history(self, asset_code: str) -> pd.DataFrame:
        """Buffered cycles of one asset, oldest first, in C-MAPSS columns."""
        with self._lock:
            state = self._assets.get(asset_code)
            rows = list(state.buffer) if state else []
        return pd.DataFrame(rows, columns=COLUMNS)

    def risk(self, asset_code: str) -> RiskLevel | None:
        with self._lock:
            state = self._assets.get(asset_code)
            return state.risk if state else None

    def last_prediction(self, asset_code: str) -> PredictionMessage | None:
        with self._lock:
            state = self._assets.get(asset_code)
            return state.last_prediction if state else None

    def _reject(self, reason: str, topic: str, detail: object = "") -> None:
        self.metrics.rejected[reason] += 1
        log.debug("rejected frame on %s (%s) %s", topic, reason, detail)

    def handle_message(self, topic: str, payload: str) -> PredictionMessage | None:
        """Transport callback; returns the prediction if this frame triggered one."""
        with self._lock:
            self.metrics.received += 1
            try:
                parts = parse_topic(topic)
                message = TelemetryMessage.from_json(payload)
            except (ValidationError, ValueError) as exc:
                self._reject("malformed", topic, exc)
                return None
            if parts.kind is not TopicKind.TELEMETRY or parts.asset_code != message.asset_code:
                self._reject("topic_mismatch", topic)
                return None

            state = self._assets.get(message.asset_code)
            if state is None:
                state = _AssetState(deque(maxlen=self.config.window), message.unit_id)
                self._assets[message.asset_code] = state
            elif message.unit_id != state.unit_id:
                self._reject("unit_mismatch", topic)
                return None
            if message.cycle == state.last_cycle:
                self._reject("duplicate", topic, message.cycle)
                return None
            if message.cycle < state.last_cycle:
                self._reject("out_of_order", topic, (message.cycle, state.last_cycle))
                return None

            state.buffer.append(message.to_row())
            state.last_cycle = message.cycle
            state.since_prediction += 1
            self.metrics.accepted += 1

            if (
                state.since_prediction >= self.config.predict_every
                and len(state.buffer) >= self.config.min_history
            ):
                state.since_prediction = 0
                return self._predict(parts.namespace, message, state)
            return None

    def _predict(
        self, namespace: TopicNamespace, message: TelemetryMessage, state: _AssetState
    ) -> PredictionMessage | None:
        started = time.perf_counter()
        history = pd.DataFrame(list(state.buffer), columns=COLUMNS)
        try:
            raw = [float(v) for v in self.predictor(history)]
            if len(raw) != 3 or not all(math.isfinite(v) for v in raw):
                raise ValueError(f"predictor returned {raw!r}")
        except Exception:
            self.metrics.predictor_errors += 1
            log.exception("predictor failed for %s at cycle %d", message.asset_code, message.cycle)
            return None
        mean = max(raw[0], 0.0)
        lower = min(max(raw[1], 0.0), mean)
        upper = max(raw[2], mean)
        risk = self.config.thresholds.classify(lower)
        prediction = PredictionMessage(
            asset_code=message.asset_code,
            unit_id=message.unit_id,
            cycle=message.cycle,
            timestamp=self.clock(),
            rul_mean=mean,
            rul_lower=lower,
            rul_upper=upper,
            risk=risk,
            model_version=self.config.model_version,
        )
        self.transport.publish(
            build_topic(message.asset_code, TopicKind.PREDICTION, namespace),
            prediction.to_json(),
            qos=self.config.qos,
        )
        self.metrics.predictions += 1

        previous = state.risk
        state.risk = risk
        state.last_prediction = prediction
        if risk.rank > (previous or RiskLevel.LOW).rank and (
            risk.rank >= self.config.alert_min_level.rank
        ):
            self._alert(namespace, prediction, previous)

        self.metrics.inference_latency.add((time.perf_counter() - started) * 1000)
        e2e = (prediction.timestamp - message.timestamp).total_seconds() * 1000
        self.metrics.end_to_end_latency.add(max(e2e, 0.0))
        return prediction

    def _alert(
        self, namespace: TopicNamespace, prediction: PredictionMessage, previous: RiskLevel | None
    ) -> None:
        alert = AlertMessage(
            asset_code=prediction.asset_code,
            unit_id=prediction.unit_id,
            cycle=prediction.cycle,
            timestamp=prediction.timestamp,
            severity=prediction.risk,
            previous_severity=previous,
            message=(
                f"{prediction.asset_code} risk escalated to {prediction.risk.value.upper()}"
                f" (was {(previous or RiskLevel.LOW).value}): RUL {prediction.rul_mean:.0f}"
                f" cycles, lower bound {prediction.rul_lower:.0f}"
                f" at cycle {prediction.cycle}"
            ),
        )
        self.transport.publish(
            build_topic(prediction.asset_code, TopicKind.ALERT, namespace),
            alert.to_json(),
            qos=self.config.qos,
        )
        self.metrics.alerts += 1
        log.warning(alert.message)
