from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from smart_maintenance.stream.transport import (
    InMemoryTransport,
    MqttConfig,
    MqttTransport,
    PublishedMessage,
    Transport,
    topic_matches,
    validate_topic_filter,
)

# --- wildcard matching ------------------------------------------------------

MATCH_TABLE = [
    # filter, topic, expected
    ("a/b/c", "a/b/c", True),
    ("a/b/c", "a/b/d", False),
    ("a/b/c", "a/b", False),
    ("a/b", "a/b/c", False),
    ("a/+/c", "a/x/c", True),
    ("a/+/c", "a/x/y/c", False),
    ("a/+", "a/", True),  # empty level is still a level
    ("+/+", "/x", True),
    ("+", "a", True),
    ("+", "a/b", False),
    ("#", "a", True),
    ("#", "a/b/c", True),
    ("a/#", "a", True),  # '#' also matches the parent level
    ("a/#", "a/b/c", True),
    ("a/#", "b/c", False),
    ("a/+/#", "a/b", True),
    ("a/+/#", "a/b/c/d", True),
    ("plant/+/+/+/+/telemetry", "plant/s/a/l/ENG-007/telemetry", True),
    ("plant/+/+/+/+/telemetry", "plant/s/a/l/ENG-007/prediction", False),
    ("plant/s/#", "plant/s/a/l/ENG-007/alert", True),
    ("plant/+/+/+/ENG-007/+", "plant/s/a/l/ENG-007/alert", True),
    ("plant/+/+/+/ENG-007/+", "plant/s/a/l/ENG-008/alert", False),
    ("#", "$SYS/broker/uptime", False),
    ("+/broker/uptime", "$SYS/broker/uptime", False),
    ("$SYS/#", "$SYS/broker/uptime", True),
    ("A/b", "a/b", False),  # case sensitive
]


@pytest.mark.parametrize(("topic_filter", "topic", "expected"), MATCH_TABLE)
def test_topic_matches_table(topic_filter, topic, expected):
    assert topic_matches(topic_filter, topic) is expected


@pytest.mark.parametrize("bad", ["", "a/#/b", "a#", "a/b+", "+a/b", "##"])
def test_invalid_filters_rejected(bad):
    with pytest.raises(ValueError):
        validate_topic_filter(bad)
    with pytest.raises(ValueError):
        topic_matches(bad, "a/b")


# --- in-memory transport ----------------------------------------------------


def test_in_memory_is_a_transport():
    assert isinstance(InMemoryTransport(), Transport)


def test_in_memory_delivers_synchronously_to_matching_subscribers():
    bus = InMemoryTransport()
    got_all, got_alerts = [], []
    bus.subscribe("plant/#", lambda t, p: got_all.append((t, p)))
    bus.subscribe("plant/+/+/+/+/alert", lambda t, p: got_alerts.append(t))
    bus.publish("plant/s/a/l/ENG-001/telemetry", "{}")
    bus.publish("plant/s/a/l/ENG-001/alert", "!", qos=1)
    bus.publish("other/topic", "x")
    assert got_all == [("plant/s/a/l/ENG-001/telemetry", "{}"), ("plant/s/a/l/ENG-001/alert", "!")]
    assert got_alerts == ["plant/s/a/l/ENG-001/alert"]
    assert bus.published[1] == PublishedMessage("plant/s/a/l/ENG-001/alert", "!", 1)
    assert [m.topic for m in bus.messages("other/#")] == ["other/topic"]


def test_in_memory_isolates_failing_subscriber():
    bus = InMemoryTransport()
    received = []

    def boom(topic, payload):
        raise RuntimeError("bad subscriber")

    bus.subscribe("#", boom)
    bus.subscribe("#", lambda t, p: received.append(p))
    bus.publish("a/b", "ok")
    assert received == ["ok"]


def test_in_memory_rejects_wildcard_publish_and_bounds_history():
    bus = InMemoryTransport(history_limit=3)
    with pytest.raises(ValueError):
        bus.publish("a/+", "x")
    for i in range(5):
        bus.publish("a/b", str(i))
    assert [m.payload for m in bus.published] == ["2", "3", "4"]


def test_in_memory_context_manager():
    with InMemoryTransport() as bus:
        assert bus.running
    assert not bus.running


# --- MQTT config -------------------------------------------------------------


def test_mqtt_config_from_env(monkeypatch):
    monkeypatch.setenv("SM_MQTT_HOST", "broker.plant.local")
    monkeypatch.setenv("SM_MQTT_PORT", "8883")
    monkeypatch.setenv("SM_MQTT_USERNAME", "edge")
    monkeypatch.setenv("SM_MQTT_PASSWORD", "s3cret")
    monkeypatch.setenv("SM_MQTT_TLS", "true")
    cfg = MqttConfig.from_env()
    assert (cfg.host, cfg.port, cfg.username, cfg.password, cfg.tls) == (
        "broker.plant.local",
        8883,
        "edge",
        "s3cret",
        True,
    )
    assert "s3cret" not in repr(cfg)
    assert MqttConfig.from_env(host="override", port=None).host == "override"


def test_mqtt_config_defaults(monkeypatch):
    for key in ("HOST", "PORT", "USERNAME", "PASSWORD", "TLS", "CLIENT_ID"):
        monkeypatch.delenv(f"SM_MQTT_{key}", raising=False)
    cfg = MqttConfig.from_env()
    assert (cfg.host, cfg.port, cfg.username, cfg.tls) == ("localhost", 1883, None, False)


# --- MQTT transport with a mocked paho client --------------------------------


def _ok():
    return SimpleNamespace(is_failure=False)


def _fail():
    return SimpleNamespace(is_failure=True)


@pytest.fixture
def paho():
    client = MagicMock(name="paho.Client")
    client.publish.return_value = SimpleNamespace(rc=0)
    created = {}

    def factory(client_id):
        created["client_id"] = client_id
        return client

    return client, factory, created


def test_mqtt_transport_configures_client(paho):
    client, factory, created = paho
    cfg = MqttConfig(host="h", port=1884, username="u", password="p", tls=True, client_id="gw-1")
    transport = MqttTransport(cfg, client_factory=factory)
    assert isinstance(transport, Transport)
    assert created["client_id"] == "gw-1"
    client.username_pw_set.assert_called_once_with("u", "p")
    client.tls_set.assert_called_once()
    client.reconnect_delay_set.assert_called_once_with(min_delay=1, max_delay=60)
    assert client.on_connect == transport._on_connect


def test_mqtt_transport_generates_client_id_and_skips_auth(paho):
    client, factory, created = paho
    MqttTransport(MqttConfig(), client_id_prefix="sm-sim", client_factory=factory)
    assert created["client_id"].startswith("sm-sim-")
    client.username_pw_set.assert_not_called()
    client.tls_set.assert_not_called()


def test_mqtt_transport_lifecycle(paho):
    client, factory, _ = paho
    with MqttTransport(MqttConfig(host="h", port=1), client_factory=factory):
        client.connect_async.assert_called_once_with("h", 1, 60)
        client.loop_start.assert_called_once()
    client.disconnect.assert_called_once()
    client.loop_stop.assert_called_once()


def test_mqtt_subscriptions_are_replayed_on_every_connect(paho):
    client, factory, _ = paho
    transport = MqttTransport(MqttConfig(), client_factory=factory)
    transport.subscribe("plant/#", lambda t, p: None, qos=1)
    client.subscribe.assert_not_called()  # not connected yet

    transport._on_connect(client, None, {}, _ok(), None)
    assert transport.connected
    client.subscribe.assert_called_once_with("plant/#", qos=1)

    transport.subscribe("other/+", lambda t, p: None)  # live subscription
    assert client.subscribe.call_count == 2

    transport._on_disconnect(client, None, {}, _fail(), None)
    assert not transport.connected
    client.subscribe.reset_mock()
    transport._on_connect(client, None, {}, _ok(), None)  # reconnect
    assert client.subscribe.call_count == 2


def test_mqtt_refused_connection_does_not_mark_connected(paho):
    client, factory, _ = paho
    transport = MqttTransport(MqttConfig(), client_factory=factory)
    transport.subscribe("a/b", lambda t, p: None)
    transport._on_connect(client, None, {}, _fail(), None)
    assert not transport.connected
    client.subscribe.assert_not_called()


def test_mqtt_on_message_routes_by_filter(paho):
    client, factory, _ = paho
    transport = MqttTransport(MqttConfig(), client_factory=factory)
    telemetry, alerts = [], []
    transport.subscribe("plant/+/+/+/+/telemetry", lambda t, p: telemetry.append(p))
    transport.subscribe("plant/+/+/+/+/alert", lambda t, p: alerts.append(p))
    msg = SimpleNamespace(topic="plant/s/a/l/ENG-001/telemetry", payload=b'{"x": 1}')
    transport._on_message(client, None, msg)
    assert telemetry == ['{"x": 1}']
    assert alerts == []


def test_mqtt_publish_and_failure_counter(paho):
    client, factory, _ = paho
    transport = MqttTransport(MqttConfig(), client_factory=factory)
    transport.publish("a/b", "x", qos=1)
    client.publish.assert_called_once_with("a/b", "x", qos=1)
    assert transport.publish_failures == 0
    client.publish.return_value = SimpleNamespace(rc=4)  # MQTT_ERR_NO_CONN
    transport.publish("a/b", "y")
    assert transport.publish_failures == 1
    with pytest.raises(ValueError):
        transport.publish("a/#", "z")


def test_default_factory_builds_paho_v2_client():
    from paho.mqtt.client import CallbackAPIVersion

    transport = MqttTransport(MqttConfig(client_id="unit-test"))
    assert transport.client._callback_api_version == CallbackAPIVersion.VERSION2
