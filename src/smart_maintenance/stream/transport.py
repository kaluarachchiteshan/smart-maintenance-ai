"""Message transports: an MQTT client for the plant broker and an in-memory bus.

Both implement :class:`Transport`, so the simulator and the stream processor
run unchanged against a real Mosquitto broker or, in tests and offline demos,
against :class:`InMemoryTransport`.
"""

from __future__ import annotations

import logging
import os
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Protocol, Self, runtime_checkable

__all__ = [
    "InMemoryTransport",
    "MessageCallback",
    "MqttConfig",
    "MqttTransport",
    "PublishedMessage",
    "Transport",
    "topic_matches",
    "validate_topic_filter",
]

log = logging.getLogger(__name__)

MessageCallback = Callable[[str, str], None]
"""Called with ``(topic, payload)`` for every message matching a subscription."""


@runtime_checkable
class Transport(Protocol):
    def publish(self, topic: str, payload: str, qos: int = 0) -> None: ...

    def subscribe(self, topic_filter: str, callback: MessageCallback, qos: int = 0) -> None: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...


def validate_topic_filter(topic_filter: str) -> None:
    """Raise ``ValueError`` unless the filter is valid per MQTT 3.1.1 section 4.7."""
    if not topic_filter:
        raise ValueError("topic filter must not be empty")
    levels = topic_filter.split("/")
    for i, level in enumerate(levels):
        if "#" in level and (level != "#" or i != len(levels) - 1):
            raise ValueError(f"'#' must occupy the last level on its own: {topic_filter!r}")
        if "+" in level and level != "+":
            raise ValueError(f"'+' must occupy a whole level: {topic_filter!r}")


def _validate_topic_name(topic: str) -> None:
    if not topic:
        raise ValueError("topic must not be empty")
    if "+" in topic or "#" in topic:
        raise ValueError(f"wildcards are not allowed in a published topic: {topic!r}")


def topic_matches(topic_filter: str, topic: str) -> bool:
    """MQTT subscription matching with ``+`` (one level) and ``#`` (this and below).

    Following the specification, wildcards in the first level never match
    system topics that start with ``$`` (for example ``$SYS/...``).
    """
    validate_topic_filter(topic_filter)
    filter_levels = topic_filter.split("/")
    topic_levels = topic.split("/")
    if topic.startswith("$") and filter_levels[0] in {"+", "#"}:
        return False
    for i, level in enumerate(filter_levels):
        if level == "#":
            return True
        if i >= len(topic_levels):
            return False
        if level not in {"+", topic_levels[i]}:
            return False
    return len(filter_levels) == len(topic_levels)


@dataclass(frozen=True)
class PublishedMessage:
    topic: str
    payload: str
    qos: int


class _SubscriptionTable:
    """Thread-safe list of (filter, callback, qos) shared by both transports."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[tuple[str, MessageCallback, int]] = []

    def add(self, topic_filter: str, callback: MessageCallback, qos: int) -> None:
        validate_topic_filter(topic_filter)
        with self._lock:
            self._entries.append((topic_filter, callback, qos))

    def entries(self) -> list[tuple[str, MessageCallback, int]]:
        with self._lock:
            return list(self._entries)

    def dispatch(self, topic: str, payload: str) -> int:
        delivered = 0
        for topic_filter, callback, _ in self.entries():
            if topic_matches(topic_filter, topic):
                try:
                    callback(topic, payload)
                except Exception:  # one bad subscriber must not stop the others
                    log.exception("subscriber for %s failed on %s", topic_filter, topic)
                delivered += 1
        return delivered


class _ContextManagerMixin:
    def start(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def stop(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()


class InMemoryTransport(_ContextManagerMixin):
    """Synchronous in-process broker: ``publish`` delivers before it returns.

    Every published message is also kept in :attr:`published` (bounded by
    ``history_limit``) so tests can assert on what went over the wire.
    """

    def __init__(self, history_limit: int | None = 10_000) -> None:
        self._subscriptions = _SubscriptionTable()
        self._history_limit = history_limit
        self.published: list[PublishedMessage] = []
        self.running = False

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def subscribe(self, topic_filter: str, callback: MessageCallback, qos: int = 0) -> None:
        self._subscriptions.add(topic_filter, callback, qos)

    def publish(self, topic: str, payload: str, qos: int = 0) -> None:
        _validate_topic_name(topic)
        self.published.append(PublishedMessage(topic, payload, qos))
        if self._history_limit is not None and len(self.published) > self._history_limit:
            del self.published[: len(self.published) - self._history_limit]
        self._subscriptions.dispatch(topic, payload)

    def messages(self, topic_filter: str = "#") -> list[PublishedMessage]:
        """Published messages whose topic matches ``topic_filter``."""
        return [m for m in self.published if topic_matches(topic_filter, m.topic)]


def _env_bool(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class MqttConfig:
    """Broker connection settings; :meth:`from_env` reads ``SM_MQTT_*`` variables."""

    host: str = "localhost"
    port: int = 1883
    client_id: str | None = None
    username: str | None = None
    password: str | None = field(default=None, repr=False)
    keepalive: int = 60
    tls: bool = False
    ca_certs: str | None = None
    reconnect_min_delay: int = 1
    reconnect_max_delay: int = 60

    @classmethod
    def from_env(cls, prefix: str = "SM_MQTT_", **overrides: Any) -> MqttConfig:
        env = {k[len(prefix) :].lower(): v for k, v in os.environ.items() if k.startswith(prefix)}
        values: dict[str, Any] = {}
        for name in ("host", "client_id", "username", "password", "ca_certs"):
            if env.get(name):
                values[name] = env[name]
        for name in ("port", "keepalive", "reconnect_min_delay", "reconnect_max_delay"):
            if env.get(name):
                values[name] = int(env[name])
        if "tls" in env:
            values["tls"] = _env_bool(env["tls"])
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)


ClientFactory = Callable[[str], Any]


def _default_client_factory(client_id: str) -> Any:
    from paho.mqtt.client import CallbackAPIVersion, Client

    return Client(
        callback_api_version=CallbackAPIVersion.VERSION2,
        client_id=client_id,
        reconnect_on_failure=True,
    )


class MqttTransport(_ContextManagerMixin):
    """paho-mqtt v2 client with automatic reconnect and re-subscription.

    Subscriptions are remembered and replayed in ``on_connect``, so a broker
    restart or network blip does not silently stop the data flow. Incoming
    messages are routed to callbacks with :func:`topic_matches`, which lets
    several components share one connection.
    """

    def __init__(
        self,
        config: MqttConfig | None = None,
        *,
        client_id_prefix: str = "smart-maintenance",
        client_factory: ClientFactory | None = None,
    ) -> None:
        self.config = config or MqttConfig.from_env()
        self.client_id = self.config.client_id or f"{client_id_prefix}-{uuid.uuid4().hex[:8]}"
        self._subscriptions = _SubscriptionTable()
        self._connected = threading.Event()
        self.publish_failures = 0
        self.client = (client_factory or _default_client_factory)(self.client_id)
        self._configure_client()

    def _configure_client(self) -> None:
        cfg = self.config
        if cfg.username:
            self.client.username_pw_set(cfg.username, cfg.password)
        if cfg.tls:
            self.client.tls_set(ca_certs=cfg.ca_certs)
        self.client.reconnect_delay_set(
            min_delay=cfg.reconnect_min_delay, max_delay=cfg.reconnect_max_delay
        )
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    def wait_connected(self, timeout: float | None = None) -> bool:
        return self._connected.wait(timeout)

    def start(self) -> None:
        log.info(
            "connecting to mqtt://%s:%d as %s", self.config.host, self.config.port, self.client_id
        )
        self.client.connect_async(self.config.host, self.config.port, self.config.keepalive)
        self.client.loop_start()

    def stop(self) -> None:
        self.client.disconnect()
        self.client.loop_stop()
        self._connected.clear()

    def subscribe(self, topic_filter: str, callback: MessageCallback, qos: int = 0) -> None:
        self._subscriptions.add(topic_filter, callback, qos)
        if self.connected:
            self.client.subscribe(topic_filter, qos=qos)

    def publish(self, topic: str, payload: str, qos: int = 0) -> None:
        _validate_topic_name(topic)
        info = self.client.publish(topic, payload, qos=qos)
        if getattr(info, "rc", 0) != 0:
            self.publish_failures += 1
            log.warning("publish to %s failed with rc=%s", topic, info.rc)

    # paho callbacks (CallbackAPIVersion.VERSION2 signatures) -------------------

    def _on_connect(
        self, client: Any, userdata: Any, flags: Any, reason_code: Any, properties: Any
    ) -> None:
        if getattr(reason_code, "is_failure", False):
            log.error("broker refused connection: %s", reason_code)
            return
        self._connected.set()
        entries = self._subscriptions.entries()
        log.info("connected; restoring %d subscription(s)", len(entries))
        for topic_filter, _, qos in entries:
            client.subscribe(topic_filter, qos=qos)

    def _on_disconnect(
        self, client: Any, userdata: Any, flags: Any, reason_code: Any, properties: Any
    ) -> None:
        self._connected.clear()
        if getattr(reason_code, "is_failure", False):
            log.warning("unexpected disconnect (%s); paho will reconnect", reason_code)

    def _on_message(self, client: Any, userdata: Any, message: Any) -> None:
        payload = message.payload
        text = payload.decode("utf-8", errors="replace") if isinstance(payload, bytes) else payload
        self._subscriptions.dispatch(message.topic, text)
