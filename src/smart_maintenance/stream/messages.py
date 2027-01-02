"""Wire format and topic namespace for plant-floor telemetry.

Topics follow an ISA-95 / Unified Namespace (UNS) hierarchy so that every
consumer on the broker can discover data by its place in the plant::

    plant/{site}/{area}/{line}/{asset_code}/{kind}

where ``kind`` is ``telemetry`` (raw sensor frames from the edge),
``prediction`` (RUL estimates from the analytics layer) or ``alert``
(risk escalations for maintenance planners).

Payloads are versioned JSON documents validated with pydantic, so a malformed
or incompatible frame is rejected at the edge of the system rather than deep
inside a model.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

try:  # Single source of truth for the C-MAPSS layout when the data package is present.
    from smart_maintenance.data.loader import COLUMNS, SENSOR_COLUMNS, SETTING_COLUMNS
except ImportError:  # pragma: no cover - keeps the stream package usable on its own
    SETTING_COLUMNS = [f"setting_{i}" for i in range(1, 4)]
    SENSOR_COLUMNS = [f"s_{i}" for i in range(1, 22)]
    COLUMNS = ["unit", "cycle", *SETTING_COLUMNS, *SENSOR_COLUMNS]

__all__ = [
    "COLUMNS",
    "SCHEMA_VERSION",
    "SENSOR_COLUMNS",
    "SETTING_COLUMNS",
    "AlertMessage",
    "PredictionMessage",
    "RiskLevel",
    "TelemetryMessage",
    "TopicKind",
    "TopicNamespace",
    "TopicParts",
    "asset_code_for_unit",
    "build_topic",
    "parse_topic",
    "topic_filter",
]

SCHEMA_VERSION = "1.0"
TOPIC_ROOT = "plant"

_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_ASSET_CODE_RE = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"


class TopicKind(StrEnum):
    TELEMETRY = "telemetry"
    PREDICTION = "prediction"
    ALERT = "alert"


class RiskLevel(StrEnum):
    """Maintenance risk bands, ordered from least to most urgent."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return _RISK_ORDER.index(self)


_RISK_ORDER = [RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL]


class TopicNamespace(NamedTuple):
    """Location of an asset group in the plant hierarchy (ISA-95 site/area/line)."""

    site: str = "site-01"
    area: str = "engine-test"
    line: str = "cell-01"


class TopicParts(NamedTuple):
    site: str
    area: str
    line: str
    asset_code: str
    kind: TopicKind

    @property
    def namespace(self) -> TopicNamespace:
        return TopicNamespace(self.site, self.area, self.line)


def asset_code_for_unit(unit: int, prefix: str = "ENG") -> str:
    """Plant asset tag for a C-MAPSS unit number, e.g. ``7 -> "ENG-007"``."""
    if unit < 0:
        raise ValueError(f"unit must be non-negative, got {unit}")
    return f"{prefix}-{unit:03d}"


def _check_segment(name: str, value: str) -> str:
    if not _SEGMENT_RE.match(value):
        raise ValueError(
            f"invalid topic segment {name}={value!r}: use letters, digits, '-', '_' or '.'"
        )
    return value


def build_topic(
    asset_code: str,
    kind: TopicKind | str = TopicKind.TELEMETRY,
    namespace: TopicNamespace | None = None,
) -> str:
    """Topic for one asset and message kind, e.g. ``plant/site-01/.../ENG-007/telemetry``."""
    ns = namespace or TopicNamespace()
    kind = TopicKind(kind)
    segments = [
        _check_segment("site", ns.site),
        _check_segment("area", ns.area),
        _check_segment("line", ns.line),
        _check_segment("asset_code", asset_code),
    ]
    return "/".join([TOPIC_ROOT, *segments, kind.value])


def parse_topic(topic: str) -> TopicParts:
    """Inverse of :func:`build_topic`; raises ``ValueError`` for foreign topics."""
    parts = topic.split("/")
    if len(parts) != 6 or parts[0] != TOPIC_ROOT:
        raise ValueError(f"topic {topic!r} does not match {TOPIC_ROOT}/site/area/line/asset/kind")
    _, site, area, line, asset_code, kind = parts
    for name, value in (("site", site), ("area", area), ("line", line), ("asset", asset_code)):
        _check_segment(name, value)
    try:
        topic_kind = TopicKind(kind)
    except ValueError as exc:
        raise ValueError(f"unknown message kind {kind!r} in topic {topic!r}") from exc
    return TopicParts(site, area, line, asset_code, topic_kind)


def topic_filter(
    kind: TopicKind | str = TopicKind.TELEMETRY,
    *,
    site: str = "+",
    area: str = "+",
    line: str = "+",
    asset_code: str = "+",
) -> str:
    """Subscription filter; any level left as ``+`` matches every value."""
    kind = TopicKind(kind)
    levels = {"site": site, "area": area, "line": line, "asset_code": asset_code}
    for name, value in levels.items():
        if value != "+":
            _check_segment(name, value)
    return "/".join([TOPIC_ROOT, *levels.values(), kind.value])


def _utc(value: datetime) -> datetime:
    # Naive timestamps are interpreted as UTC; aware ones are normalised to UTC.
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class _Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    schema_version: str = SCHEMA_VERSION
    asset_code: str = Field(pattern=_ASSET_CODE_RE, max_length=64)
    unit_id: int = Field(ge=0)
    cycle: int = Field(ge=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("timestamp")
    @classmethod
    def _timestamp_utc(cls, value: datetime) -> datetime:
        return _utc(value)

    @field_validator("schema_version")
    @classmethod
    def _schema_major(cls, value: str) -> str:
        if value.split(".", 1)[0] != SCHEMA_VERSION.split(".", 1)[0]:
            raise ValueError(f"unsupported schema_version {value!r}; expected {SCHEMA_VERSION}")
        return value

    def to_json(self) -> str:
        return self.model_dump_json()

    @classmethod
    def from_json(cls, payload: str | bytes) -> Self:
        return cls.model_validate_json(payload)


class TelemetryMessage(_Message):
    """One operating cycle of one engine as reported by the edge gateway."""

    settings: dict[str, float]
    sensors: dict[str, float]

    @field_validator("settings")
    @classmethod
    def _known_settings(cls, value: dict[str, float]) -> dict[str, float]:
        unknown = set(value) - set(SETTING_COLUMNS)
        if unknown:
            raise ValueError(f"unknown settings {sorted(unknown)}")
        return value

    @field_validator("sensors")
    @classmethod
    def _known_sensors(cls, value: dict[str, float]) -> dict[str, float]:
        unknown = set(value) - set(SENSOR_COLUMNS)
        if unknown:
            raise ValueError(f"unknown sensors {sorted(unknown)}")
        if not value:
            raise ValueError("telemetry frame carries no sensor readings")
        return value

    def to_row(self) -> dict[str, float | int]:
        """Row in C-MAPSS column order; channels missing from the frame become NaN."""
        row: dict[str, float | int] = {"unit": self.unit_id, "cycle": self.cycle}
        for col in SETTING_COLUMNS:
            row[col] = self.settings.get(col, float("nan"))
        for col in SENSOR_COLUMNS:
            row[col] = self.sensors.get(col, float("nan"))
        return row

    @classmethod
    def from_row(
        cls,
        row: Mapping[str, Any],
        *,
        asset_code: str | None = None,
        timestamp: datetime | None = None,
    ) -> TelemetryMessage:
        """Build a frame from a C-MAPSS row (``unit``, ``cycle``, settings, sensors)."""
        unit = int(row["unit"])
        return cls(
            asset_code=asset_code or asset_code_for_unit(unit),
            unit_id=unit,
            cycle=int(row["cycle"]),
            timestamp=timestamp or datetime.now(UTC),
            settings={c: float(row[c]) for c in SETTING_COLUMNS if c in row},
            sensors={c: float(row[c]) for c in SENSOR_COLUMNS if c in row},
        )


class PredictionMessage(_Message):
    """Remaining-useful-life estimate with an uncertainty band, in cycles."""

    rul_mean: float = Field(ge=0)
    rul_lower: float = Field(ge=0)
    rul_upper: float = Field(ge=0)
    risk: RiskLevel
    model_version: str = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def _ordered_band(self) -> PredictionMessage:
        if not self.rul_lower <= self.rul_mean <= self.rul_upper:
            raise ValueError("expected rul_lower <= rul_mean <= rul_upper")
        return self


class AlertMessage(_Message):
    """Raised when an asset moves into a more urgent risk band."""

    severity: RiskLevel
    message: str = Field(min_length=1, max_length=1000)
    previous_severity: RiskLevel | None = None
