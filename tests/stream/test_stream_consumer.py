from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from smart_maintenance.stream.consumer import (
    ProcessorConfig,
    RiskThresholds,
    StreamProcessor,
    naive_life_predictor,
)
from smart_maintenance.stream.messages import (
    COLUMNS,
    SENSOR_COLUMNS,
    SETTING_COLUMNS,
    AlertMessage,
    PredictionMessage,
    RiskLevel,
    TelemetryMessage,
    TopicKind,
    TopicNamespace,
    build_topic,
    topic_filter,
)
from smart_maintenance.stream.simulator import FleetSimulator, SimulatorConfig
from smart_maintenance.stream.transport import InMemoryTransport

T0 = datetime(2026, 1, 1, tzinfo=UTC)
NS = TopicNamespace("site-01", "engine-test", "cell-01")


class FakePredictor:
    """Records each history it sees; RUL comes from a cycle -> rul_lower table."""

    def __init__(self, rul_by_cycle=None, default: float = 150.0, width: float = 10.0):
        self.rul_by_cycle = rul_by_cycle or {}
        self.default = default
        self.width = width
        self.calls: list[pd.DataFrame] = []

    def __call__(self, history: pd.DataFrame):
        self.calls.append(history)
        lower = self.rul_by_cycle.get(int(history["cycle"].iloc[-1]), self.default)
        return lower + self.width, lower, lower + 2 * self.width


def frame(cycle: int, asset: str = "ENG-001", unit: int = 1, **overrides) -> tuple[str, str]:
    msg = TelemetryMessage(
        asset_code=asset,
        unit_id=unit,
        cycle=cycle,
        timestamp=T0 + timedelta(seconds=cycle),
        settings={c: 0.0 for c in SETTING_COLUMNS},
        sensors={c: 100.0 + cycle for c in SENSOR_COLUMNS},
        **overrides,
    )
    return build_topic(asset, TopicKind.TELEMETRY, NS), msg.to_json()


def make(predictor=None, **config):
    bus = InMemoryTransport(history_limit=None)
    predictor = predictor or FakePredictor()
    clock_value = [T0]

    def clock():
        return clock_value[0]

    proc = StreamProcessor(bus, predictor, ProcessorConfig(**config), clock=clock)
    proc.start()
    return proc, bus, predictor, clock_value


def predictions(bus) -> list[PredictionMessage]:
    return [
        PredictionMessage.from_json(m.payload)
        for m in bus.messages(topic_filter(TopicKind.PREDICTION))
    ]


def alerts(bus) -> list[AlertMessage]:
    return [AlertMessage.from_json(m.payload) for m in bus.messages(topic_filter(TopicKind.ALERT))]


# --- buffering ----------------------------------------------------------------


def test_buffer_is_bounded_and_in_cmapss_format():
    proc, bus, _, _ = make(window=5, predict_every=100)
    for c in range(1, 13):
        bus.publish(*frame(c))
    hist = proc.history("ENG-001")
    assert list(hist.columns) == COLUMNS
    assert hist["cycle"].tolist() == [8, 9, 10, 11, 12]
    assert (hist["unit"] == 1).all()
    assert hist["s_2"].iloc[-1] == 112.0
    assert proc.metrics.accepted == 12
    assert proc.history("ENG-404").empty


def test_assets_are_buffered_independently():
    proc, bus, _, _ = make(predict_every=100)
    bus.publish(*frame(1, "ENG-001", 1))
    bus.publish(*frame(1, "ENG-002", 2))
    bus.publish(*frame(2, "ENG-002", 2))
    assert proc.assets == ["ENG-001", "ENG-002"]
    assert len(proc.history("ENG-002")) == 2


def test_gaps_from_dropped_frames_are_accepted():
    proc, bus, _, _ = make(predict_every=100)
    for c in (1, 2, 5, 9):
        bus.publish(*frame(c))
    assert proc.history("ENG-001")["cycle"].tolist() == [1, 2, 5, 9]
    assert proc.metrics.rejected_total == 0


# --- validation ---------------------------------------------------------------


def test_rejects_duplicates_and_out_of_order():
    proc, bus, _, _ = make(predict_every=100)
    for c in (1, 2, 3, 3, 2, 4):
        bus.publish(*frame(c))
    assert proc.history("ENG-001")["cycle"].tolist() == [1, 2, 3, 4]
    assert proc.metrics.rejected == {"duplicate": 1, "out_of_order": 1}
    assert proc.metrics.received == 6
    assert proc.metrics.accepted == 4


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "{}",
        json.dumps({"asset_code": "ENG-001", "unit_id": 1, "cycle": 1}),
        frame(1, schema_version="1.0")[1].replace('"1.0"', '"9.0"'),
        frame(1)[1].replace('"s_2"', '"s_99"'),
    ],
)
def test_rejects_malformed_payloads(payload):
    proc, bus, _, _ = make()
    bus.publish(build_topic("ENG-001", TopicKind.TELEMETRY, NS), payload)
    assert proc.metrics.rejected == {"malformed": 1}
    assert proc.assets == []


def test_rejects_topic_asset_mismatch_and_unit_change():
    proc, bus, _, _ = make(predict_every=100)
    _, payload = frame(1, "ENG-002", 2)
    proc.handle_message(build_topic("ENG-001", TopicKind.TELEMETRY, NS), payload)
    proc.handle_message("plant/x/y/z/ENG-002/alert", payload)
    proc.handle_message("not/a/uns/topic", payload)
    bus.publish(*frame(1, "ENG-003", 3))
    bus.publish(*frame(2, "ENG-003", 4))
    assert proc.metrics.rejected == {"topic_mismatch": 2, "malformed": 1, "unit_mismatch": 1}


# --- prediction cadence ---------------------------------------------------------


def test_predicts_every_k_accepted_cycles():
    proc, bus, predictor, _ = make(window=4, predict_every=3)
    for c in range(1, 11):
        bus.publish(*frame(c))
    preds = predictions(bus)
    assert [p.cycle for p in preds] == [3, 6, 9]
    assert [len(h) for h in predictor.calls] == [3, 4, 4]
    assert predictor.calls[-1]["cycle"].tolist() == [6, 7, 8, 9]
    assert proc.metrics.predictions == 3


def test_rejected_frames_do_not_advance_cadence():
    _, bus, _, _ = make(predict_every=3)
    for c in (1, 2, 2, 2, 3):
        bus.publish(*frame(c))
    assert [p.cycle for p in predictions(bus)] == [3]


def test_min_history_delays_first_prediction():
    _, bus, _, _ = make(window=10, predict_every=2, min_history=5)
    for c in range(1, 9):
        bus.publish(*frame(c))
    assert [p.cycle for p in predictions(bus)] == [5, 7]


def test_prediction_message_contents_and_topic():
    proc, bus, _, _ = make(FakePredictor(default=80.0), predict_every=1, model_version="xgb-1.0")
    returned = proc.handle_message(*frame(1, "ENG-007", 7))
    [msg] = bus.messages(topic_filter(TopicKind.PREDICTION))
    assert msg.topic == "plant/site-01/engine-test/cell-01/ENG-007/prediction"
    pred = PredictionMessage.from_json(msg.payload)
    assert pred == returned
    assert (pred.rul_lower, pred.rul_mean, pred.rul_upper) == (80.0, 90.0, 100.0)
    assert pred.risk is RiskLevel.MEDIUM
    assert pred.model_version == "xgb-1.0"
    assert proc.risk("ENG-007") is RiskLevel.MEDIUM
    assert proc.last_prediction("ENG-007") == pred


def test_predictions_follow_the_source_namespace():
    _, bus, _, _ = make(predict_every=1)
    ns = TopicNamespace("kandy", "shop-2", "bay-9")
    _, payload = frame(1)
    bus.publish(build_topic("ENG-001", TopicKind.TELEMETRY, ns), payload)
    assert bus.messages("plant/kandy/shop-2/bay-9/ENG-001/prediction")


def test_predictor_output_is_sanitised():
    _, bus, _, _ = make(lambda h: (10.0, 25.0, 5.0), predict_every=1)
    bus.publish(*frame(1))
    [pred] = predictions(bus)
    assert pred.rul_lower <= pred.rul_mean <= pred.rul_upper
    assert pred.rul_mean == 10.0


@pytest.mark.parametrize(
    "predictor",
    [
        lambda h: (_ for _ in ()).throw(RuntimeError("model crashed")),
        lambda h: (float("nan"), 1.0, 2.0),
        lambda h: (1.0, 2.0),
    ],
)
def test_predictor_failures_are_counted_not_raised(predictor):
    proc, bus, _, _ = make(predictor, predict_every=1)
    bus.publish(*frame(1))
    bus.publish(*frame(2))
    assert proc.metrics.predictor_errors == 2
    assert predictions(bus) == []
    assert proc.metrics.accepted == 2


# --- risk & alerts ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("rul_lower", "risk"),
    [
        (0, RiskLevel.CRITICAL),
        (20, RiskLevel.CRITICAL),
        (20.5, RiskLevel.HIGH),
        (50, RiskLevel.HIGH),
        (100, RiskLevel.MEDIUM),
        (100.1, RiskLevel.LOW),
    ],
)
def test_risk_thresholds(rul_lower, risk):
    assert RiskThresholds().classify(rul_lower) is risk


def test_custom_thresholds_and_validation():
    assert RiskThresholds(critical=5, high=10, medium=15).classify(12) is RiskLevel.MEDIUM
    with pytest.raises(ValueError):
        RiskThresholds(critical=60, high=50)


def test_alerts_only_on_escalation():
    # rul_lower per prediction cycle: LOW, MEDIUM, MEDIUM, HIGH, MEDIUM, HIGH, CRITICAL
    lowers = {1: 150, 2: 90, 3: 80, 4: 45, 5: 70, 6: 40, 7: 10}
    proc, bus, _, _ = make(FakePredictor(lowers), predict_every=1)
    for c in range(1, 8):
        bus.publish(*frame(c))
    got = alerts(bus)
    assert [(a.cycle, a.severity, a.previous_severity) for a in got] == [
        (2, RiskLevel.MEDIUM, RiskLevel.LOW),
        (4, RiskLevel.HIGH, RiskLevel.MEDIUM),
        (6, RiskLevel.HIGH, RiskLevel.MEDIUM),
        (7, RiskLevel.CRITICAL, RiskLevel.HIGH),
    ]
    assert proc.metrics.alerts == 4
    assert "ENG-001" in got[-1].message and "CRITICAL" in got[-1].message
    assert bus.messages("plant/+/+/+/ENG-001/alert")


def test_first_prediction_already_critical_alerts():
    _, bus, _, _ = make(FakePredictor(default=5), predict_every=1)
    bus.publish(*frame(1))
    [alert] = alerts(bus)
    assert alert.severity is RiskLevel.CRITICAL
    assert alert.previous_severity is None


def test_alert_min_level():
    _, bus, _, _ = make(
        FakePredictor({1: 90, 2: 40}), predict_every=1, alert_min_level=RiskLevel.HIGH
    )
    bus.publish(*frame(1))
    bus.publish(*frame(2))
    assert [a.severity for a in alerts(bus)] == [RiskLevel.HIGH]


# --- metrics ------------------------------------------------------------------------


def test_metrics_snapshot_and_latency():
    proc, bus, _, clock_value = make(predict_every=2)
    clock_value[0] = T0 + timedelta(seconds=2, milliseconds=250)
    bus.publish(*frame(1))
    bus.publish(*frame(2))
    bus.publish(*frame(2))
    snap = proc.metrics.snapshot()
    assert snap["received"] == 3
    assert snap["accepted"] == 2
    assert snap["rejected"] == 1
    assert snap["rejected_by_reason"] == {"duplicate": 1}
    assert snap["predictions"] == 1
    assert snap["end_to_end_latency"]["last_ms"] == pytest.approx(250.0)
    assert snap["inference_latency"]["max_ms"] >= 0
    json.dumps(snap)


@pytest.mark.parametrize(
    "kwargs", [{"window": 0}, {"predict_every": 0}, {"window": 5, "min_history": 6}]
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        ProcessorConfig(**kwargs)


def test_naive_life_predictor():
    hist = pd.DataFrame({"cycle": [1, 2, 106]})
    mean, lower, upper = naive_life_predictor(206, spread=0.5)(hist)
    assert (mean, lower, upper) == (100.0, 50.0, 150.0)
    assert naive_life_predictor(10)(hist) == (0.0, 0.0, 0.0)


# --- end to end ---------------------------------------------------------------------


def test_simulator_to_processor_with_faults(fleet_factory):
    fleet = fleet_factory({u: 60 for u in range(1, 6)})
    bus = InMemoryTransport(history_limit=None)
    proc = StreamProcessor(bus, naive_life_predictor(60), ProcessorConfig(predict_every=5))
    proc.start()
    sim = FleetSimulator(
        fleet,
        bus,
        SimulatorConfig(cycles_per_second=0, drop_rate=0.1, duplicate_rate=0.1, seed=4),
    )
    sim.run()
    m = proc.metrics
    assert m.received == sim.stats.published + sim.stats.duplicates
    assert m.rejected == {"duplicate": sim.stats.duplicates}
    assert m.accepted == sim.stats.published
    assert m.predictions > 0
    assert m.alerts > 0
    assert all(proc.risk(a) is RiskLevel.CRITICAL for a in sim.asset_codes)
