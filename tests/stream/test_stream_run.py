from __future__ import annotations

import json
import sys
import threading
import types
from pathlib import Path

import pytest

from smart_maintenance.stream import run
from smart_maintenance.stream.consumer import ProcessorConfig
from smart_maintenance.stream.messages import TopicKind, topic_filter
from smart_maintenance.stream.simulator import SimulatorConfig
from smart_maintenance.stream.transport import InMemoryTransport, MqttTransport

MOSQUITTO_CONF = Path(__file__).resolve().parents[2] / "docker" / "mosquitto" / "mosquitto.conf"


def test_parser_subcommands():
    parser = run.build_parser()
    sim = parser.parse_args(
        ["simulate", "--broker", "localhost", "--speed", "2", "--units", "1", "3"]
    )
    assert (sim.command, sim.broker, sim.speed, sim.units) == ("simulate", "localhost", 2.0, [1, 3])
    proc = parser.parse_args(["process", "--predict-every", "3", "--critical", "15"])
    assert (proc.command, proc.predict_every, proc.critical, proc.qos) == ("process", 3, 15.0, 1)
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_run_simulator_with_dataframe(fleet):
    bus = InMemoryTransport(history_limit=None)
    stats = run.run_simulator(
        data=fleet, transport=bus, config=SimulatorConfig(cycles_per_second=0), max_messages=10
    )
    assert stats.published == 10 == len(bus.published)
    assert not bus.running  # transport is stopped afterwards


def test_run_processor_stops_on_duration_and_event(fleet):
    bus = InMemoryTransport()
    metrics = run.run_processor(transport=bus, duration=0.01, config=ProcessorConfig())
    assert metrics.received == 0

    stop = threading.Event()
    stop.set()
    assert run.run_processor(transport=bus, stop_event=stop).predictions == 0


def test_processor_sees_simulator_on_shared_bus(fleet):
    bus = InMemoryTransport(history_limit=None)
    stop = threading.Event()

    def on_telemetry(topic, payload):
        if len(bus.messages(topic_filter(TopicKind.PREDICTION))) >= 3:
            stop.set()

    bus.subscribe(topic_filter(TopicKind.TELEMETRY), on_telemetry)
    worker = threading.Thread(
        target=run.run_processor,
        kwargs={"transport": bus, "stop_event": stop, "config": ProcessorConfig(predict_every=2)},
    )
    worker.start()
    # Give the processor a moment to subscribe before replaying.
    for _ in range(100):
        if len(bus._subscriptions.entries()) >= 2:
            break
        stop.wait(0.01)
    run.run_simulator(data=fleet, transport=bus, config=SimulatorConfig(cycles_per_second=0))
    stop.set()
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert len(bus.messages(topic_filter(TopicKind.PREDICTION))) >= 3


def test_main_simulate_prints_stats(monkeypatch, capsys, fleet):
    monkeypatch.setitem(
        sys.modules,
        "smart_maintenance.data.loader",
        types.SimpleNamespace(load_split=lambda *a, **k: fleet),
    )
    bus = InMemoryTransport()
    code = run.main(
        ["simulate", "--speed", "0", "--max-messages", "5", "--site", "colombo"], transport=bus
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out)["published"] == 5
    assert all(m.topic.startswith("plant/colombo/") for m in bus.published)


def test_main_process_prints_metrics(capsys):
    bus = InMemoryTransport()
    code = run.main(["process", "--duration", "0.01", "--area", "hangar"], transport=bus)
    assert code == 0
    assert json.loads(capsys.readouterr().out)["received"] == 0
    entries = bus._subscriptions.entries()
    assert entries[0][0] == "plant/site-01/hangar/cell-01/+/telemetry"


def test_load_predictor_specs(monkeypatch):
    module = types.ModuleType("fake_models")
    module.predict = lambda history: (1.0, 0.5, 2.0)
    module.load = lambda: module.predict
    module.not_callable = 3
    monkeypatch.setitem(sys.modules, "fake_models", module)

    assert run.load_predictor("fake_models:predict") is module.predict
    assert run.load_predictor("fake_models:load()") is module.predict
    assert callable(run.load_predictor(None))
    with pytest.raises(ValueError):
        run.load_predictor("fake_models")
    with pytest.raises(TypeError):
        run.load_predictor("fake_models:not_callable")


def test_default_transport_is_mqtt(monkeypatch):
    monkeypatch.delenv("SM_MQTT_HOST", raising=False)
    transport = run._mqtt_transport("broker.local", 1884, "simulator")
    assert isinstance(transport, MqttTransport)
    assert (transport.config.host, transport.config.port) == ("broker.local", 1884)
    assert transport.client_id.startswith("sm-simulator-")


def test_mosquitto_config_is_local_dev_only():
    text = MOSQUITTO_CONF.read_text(encoding="utf-8")
    directives = {
        line.split()[0]: line.split()[1:]
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert directives["listener"][0] == "1883"
    assert directives["allow_anonymous"] == ["true"]
    assert directives["persistence"] == ["false"]
    assert "PRODUCTION" in text and "TLS" in text
