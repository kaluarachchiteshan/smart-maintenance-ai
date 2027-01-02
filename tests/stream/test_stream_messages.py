from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from smart_maintenance.stream.messages import (
    COLUMNS,
    SCHEMA_VERSION,
    SENSOR_COLUMNS,
    SETTING_COLUMNS,
    AlertMessage,
    PredictionMessage,
    RiskLevel,
    TelemetryMessage,
    TopicKind,
    TopicNamespace,
    TopicParts,
    asset_code_for_unit,
    build_topic,
    parse_topic,
    topic_filter,
)

TS = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


def _telemetry(**overrides) -> TelemetryMessage:
    values = {
        "asset_code": "ENG-007",
        "unit_id": 7,
        "cycle": 42,
        "timestamp": TS,
        "settings": {c: 0.001 * i for i, c in enumerate(SETTING_COLUMNS)},
        "sensors": {c: 500.0 + i for i, c in enumerate(SENSOR_COLUMNS)},
    }
    values.update(overrides)
    return TelemetryMessage(**values)


# --- topics -----------------------------------------------------------------


def test_asset_code_for_unit():
    assert asset_code_for_unit(7) == "ENG-007"
    assert asset_code_for_unit(123) == "ENG-123"
    assert asset_code_for_unit(1000) == "ENG-1000"
    with pytest.raises(ValueError):
        asset_code_for_unit(-1)


def test_build_topic_default_namespace():
    assert build_topic("ENG-007") == "plant/site-01/engine-test/cell-01/ENG-007/telemetry"


@pytest.mark.parametrize("kind", list(TopicKind))
def test_build_parse_roundtrip(kind):
    ns = TopicNamespace("colombo", "mro-hangar", "line-2")
    topic = build_topic("ENG-042", kind, ns)
    assert topic == f"plant/colombo/mro-hangar/line-2/ENG-042/{kind.value}"
    parts = parse_topic(topic)
    assert parts == TopicParts("colombo", "mro-hangar", "line-2", "ENG-042", kind)
    assert parts.namespace == ns


def test_build_topic_accepts_kind_as_string():
    assert build_topic("ENG-001", "alert").endswith("/ENG-001/alert")


@pytest.mark.parametrize("bad", ["", "a/b", "+", "#", "site 1", "-lead"])
def test_build_topic_rejects_bad_segments(bad):
    with pytest.raises(ValueError):
        build_topic(bad)
    with pytest.raises(ValueError):
        build_topic("ENG-001", namespace=TopicNamespace(site=bad))


@pytest.mark.parametrize(
    "topic",
    [
        "plant/site/area/line/ENG-001",
        "factory/site/area/line/ENG-001/telemetry",
        "plant/site/area/line/ENG-001/telemetry/extra",
        "plant/site/area/line/ENG-001/vibration",
        "plant/site/+/line/ENG-001/telemetry",
        "",
    ],
)
def test_parse_topic_rejects_foreign_topics(topic):
    with pytest.raises(ValueError):
        parse_topic(topic)


def test_topic_filter():
    assert topic_filter() == "plant/+/+/+/+/telemetry"
    assert topic_filter(TopicKind.ALERT, site="colombo") == "plant/colombo/+/+/+/alert"
    with pytest.raises(ValueError):
        topic_filter(site="a/b")


# --- payloads ---------------------------------------------------------------


def test_telemetry_json_roundtrip():
    msg = _telemetry()
    payload = msg.to_json()
    doc = json.loads(payload)
    assert doc["schema_version"] == SCHEMA_VERSION
    assert doc["asset_code"] == "ENG-007"
    assert TelemetryMessage.from_json(payload) == msg
    assert TelemetryMessage.from_json(payload.encode()) == msg


def test_timestamp_normalised_to_utc():
    plus_530 = timezone(timedelta(hours=5, minutes=30))
    msg = _telemetry(timestamp=datetime(2026, 3, 1, 17, 30, tzinfo=plus_530))
    assert msg.timestamp == TS
    assert msg.timestamp.tzinfo == UTC
    naive = _telemetry(timestamp=datetime(2026, 3, 1, 12, 0))
    assert naive.timestamp == TS


def test_telemetry_default_timestamp_is_utc_now():
    msg = _telemetry(timestamp=datetime.now(UTC))
    values = msg.model_dump(exclude={"timestamp"})
    fresh = TelemetryMessage(**values)
    assert fresh.timestamp.tzinfo == UTC


@pytest.mark.parametrize(
    "overrides",
    [
        {"asset_code": "ENG 007"},
        {"asset_code": "ENG/007"},
        {"cycle": 0},
        {"unit_id": -1},
        {"sensors": {}},
        {"sensors": {"s_99": 1.0}},
        {"settings": {"setting_9": 1.0}},
        {"sensors": {"s_1": math.nan}},
        {"sensors": {"s_1": math.inf}},
        {"schema_version": "2.0"},
    ],
)
def test_telemetry_validation_errors(overrides):
    with pytest.raises(ValidationError):
        _telemetry(**overrides)


def test_minor_schema_version_is_accepted():
    assert _telemetry(schema_version="1.3").schema_version == "1.3"


def test_extra_fields_and_garbage_rejected():
    doc = json.loads(_telemetry().to_json())
    doc["firmware"] = "x"
    with pytest.raises(ValidationError):
        TelemetryMessage.from_json(json.dumps(doc))
    with pytest.raises(ValidationError):
        TelemetryMessage.from_json("not json")


def test_messages_are_immutable():
    msg = _telemetry()
    with pytest.raises(ValidationError):
        msg.cycle = 1  # type: ignore[misc]


def test_row_roundtrip_and_missing_channels():
    msg = _telemetry()
    row = msg.to_row()
    assert list(row) == COLUMNS
    assert row["unit"] == 7 and row["cycle"] == 42
    assert TelemetryMessage.from_row(row, timestamp=TS) == msg

    partial = _telemetry(sensors={"s_2": 642.0})
    partial_row = partial.to_row()
    assert partial_row["s_2"] == 642.0
    assert math.isnan(partial_row["s_3"])


def test_from_row_derives_asset_code():
    row = _telemetry().to_row()
    row["unit"] = 12
    assert TelemetryMessage.from_row(row).asset_code == "ENG-012"


def test_prediction_roundtrip_and_band_check():
    pred = PredictionMessage(
        asset_code="ENG-007",
        unit_id=7,
        cycle=42,
        timestamp=TS,
        rul_mean=80.0,
        rul_lower=60.0,
        rul_upper=95.0,
        risk=RiskLevel.MEDIUM,
        model_version="xgb-1.2.0",
    )
    assert PredictionMessage.from_json(pred.to_json()) == pred
    assert json.loads(pred.to_json())["risk"] == "medium"
    with pytest.raises(ValidationError):
        PredictionMessage(**{**pred.model_dump(), "rul_lower": 90.0})
    with pytest.raises(ValidationError):
        PredictionMessage(**{**pred.model_dump(), "rul_mean": -1.0})


def test_alert_roundtrip():
    alert = AlertMessage(
        asset_code="ENG-007",
        unit_id=7,
        cycle=42,
        timestamp=TS,
        severity=RiskLevel.CRITICAL,
        previous_severity=RiskLevel.HIGH,
        message="ENG-007 risk escalated to CRITICAL",
    )
    assert AlertMessage.from_json(alert.to_json()) == alert
    with pytest.raises(ValidationError):
        AlertMessage(**{**alert.model_dump(), "message": ""})


def test_risk_level_ordering():
    ranks = [level.rank for level in RiskLevel]
    assert ranks == sorted(ranks) == [0, 1, 2, 3]
    assert RiskLevel.CRITICAL.rank > RiskLevel.HIGH.rank > RiskLevel.MEDIUM.rank
