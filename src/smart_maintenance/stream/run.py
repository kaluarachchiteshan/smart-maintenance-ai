"""Command-line entry points for the streaming layer.

Examples::

    docker run -p 1883:1883 -v ./docker/mosquitto:/mosquitto/config eclipse-mosquitto:2
    python -m smart_maintenance.stream.run simulate --broker localhost --speed 5 --noise 0.5
    python -m smart_maintenance.stream.run process --broker localhost --predict-every 5

Broker credentials are read from ``SM_MQTT_USERNAME`` / ``SM_MQTT_PASSWORD``
(and ``SM_MQTT_TLS``, ``SM_MQTT_CA_CERTS``) rather than the command line, so
they never end up in shell history or process listings.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from smart_maintenance.stream.consumer import (
    Predictor,
    ProcessorConfig,
    ProcessorMetrics,
    RiskThresholds,
    StreamProcessor,
    naive_life_predictor,
)
from smart_maintenance.stream.messages import TopicKind, TopicNamespace, topic_filter
from smart_maintenance.stream.simulator import FleetSimulator, SimulatorConfig, SimulatorStats
from smart_maintenance.stream.transport import MqttConfig, MqttTransport, Transport

__all__ = ["build_parser", "load_predictor", "main", "run_processor", "run_simulator"]

log = logging.getLogger("smart_maintenance.stream")


def _mqtt_transport(broker: str | None, port: int | None, role: str) -> MqttTransport:
    config = MqttConfig.from_env(host=broker, port=port)
    return MqttTransport(config, client_id_prefix=f"sm-{role}")


def load_predictor(spec: str | None) -> Predictor:
    """Resolve ``"package.module:factory"`` to a predictor.

    A trailing ``()`` calls the attribute once and uses its return value, which
    suits factories that load a trained model from disk, for example
    ``"smart_maintenance.models.serve:load_predictor()"``. ``None`` selects
    :func:`naive_life_predictor`.
    """
    if not spec:
        return naive_life_predictor()
    module_name, _, attr = spec.partition(":")
    call = attr.endswith("()")
    attr = attr.removesuffix("()")
    if not module_name or not attr:
        raise ValueError(f"predictor spec must look like 'module:callable', got {spec!r}")
    target = getattr(importlib.import_module(module_name), attr)
    predictor = target() if call else target
    if not callable(predictor):
        raise TypeError(f"{spec!r} did not resolve to a callable predictor")
    return predictor


def run_simulator(
    *,
    broker: str | None = "localhost",
    port: int | None = None,
    subset: str = "FD001",
    split: str = "test",
    raw_dir: Path | None = None,
    data: pd.DataFrame | None = None,
    config: SimulatorConfig | None = None,
    namespace: TopicNamespace | None = None,
    units: Sequence[int] | None = None,
    max_messages: int | None = None,
    transport: Transport | None = None,
) -> SimulatorStats:
    """Replay a C-MAPSS split (or ``data``) onto the broker until done or interrupted."""
    transport = transport or _mqtt_transport(broker, port, "simulator")
    if data is None:
        from smart_maintenance.data.loader import load_split

        data = load_split(subset, split, raw_dir=raw_dir)
    simulator = FleetSimulator(data, transport, config, namespace=namespace, units=units)
    transport.start()
    if isinstance(transport, MqttTransport) and not transport.wait_connected(timeout=10):
        log.warning("broker not reachable yet; frames are published as soon as it connects")
    try:
        return simulator.run(max_messages=max_messages)
    except KeyboardInterrupt:
        log.info("interrupted")
        return simulator.stats
    finally:
        transport.stop()


def run_processor(
    *,
    broker: str | None = "localhost",
    port: int | None = None,
    predictor: Predictor | None = None,
    config: ProcessorConfig | None = None,
    duration: float | None = None,
    report_every: float = 30.0,
    stop_event: threading.Event | None = None,
    transport: Transport | None = None,
) -> ProcessorMetrics:
    """Run the stream processor until ``duration`` elapses or ``stop_event`` is set."""
    transport = transport or _mqtt_transport(broker, port, "processor")
    processor = StreamProcessor(transport, predictor or naive_life_predictor(), config)
    stop_event = stop_event or threading.Event()
    processor.start()
    transport.start()
    deadline = None if duration is None else time.monotonic() + duration
    next_report = time.monotonic() + report_every
    try:
        while not stop_event.is_set():
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                break
            if now >= next_report:
                log.info("metrics %s", json.dumps(processor.metrics.snapshot()))
                next_report = now + report_every
            wait = 0.5 if deadline is None else min(0.5, max(deadline - now, 0.0))
            stop_event.wait(wait)
    except KeyboardInterrupt:
        log.info("interrupted")
    finally:
        transport.stop()
    log.info("final metrics %s", json.dumps(processor.metrics.snapshot()))
    return processor.metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m smart_maintenance.stream.run",
        description="Real-time telemetry simulator and RUL stream processor over MQTT.",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    sub = parser.add_subparsers(dest="command", required=True)

    def add_broker_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--broker", default=None, help="MQTT host (default: SM_MQTT_HOST or localhost)"
        )
        p.add_argument("--port", type=int, default=None, help="MQTT port (default: 1883)")
        p.add_argument("--site", default=TopicNamespace().site)
        p.add_argument("--area", default=TopicNamespace().area)
        p.add_argument("--line", default=TopicNamespace().line)

    sim = sub.add_parser("simulate", help="replay C-MAPSS engines as live telemetry")
    add_broker_args(sim)
    sim.add_argument("--subset", default="FD001")
    sim.add_argument("--split", default="test", choices=["train", "test"])
    sim.add_argument("--raw-dir", type=Path, default=None)
    sim.add_argument("--speed", type=float, default=10.0, help="cycles per second (0 = max)")
    sim.add_argument("--units", type=int, nargs="*", default=None, help="only these unit ids")
    sim.add_argument("--noise", type=float, default=0.0, help="sensor noise in std units")
    sim.add_argument("--drop-rate", type=float, default=0.0)
    sim.add_argument("--outlier-rate", type=float, default=0.0)
    sim.add_argument("--duplicate-rate", type=float, default=0.0)
    sim.add_argument("--no-random-start", action="store_true")
    sim.add_argument("--seed", type=int, default=42)
    sim.add_argument("--qos", type=int, default=0, choices=[0, 1, 2])
    sim.add_argument("--max-messages", type=int, default=None)

    proc = sub.add_parser("process", help="consume telemetry, publish predictions and alerts")
    add_broker_args(proc)
    proc.add_argument("--window", type=int, default=50)
    proc.add_argument("--predict-every", type=int, default=5)
    proc.add_argument("--min-history", type=int, default=1)
    proc.add_argument("--critical", type=float, default=20.0)
    proc.add_argument("--high", type=float, default=50.0)
    proc.add_argument("--medium", type=float, default=100.0)
    proc.add_argument("--model-version", default="naive-life-206")
    proc.add_argument(
        "--predictor",
        default=None,
        help="'module:callable' returning (rul_mean, rul_lower, rul_upper) for a history frame",
    )
    proc.add_argument("--duration", type=float, default=None, help="seconds to run")
    proc.add_argument("--qos", type=int, default=1, choices=[0, 1, 2])
    return parser


def main(argv: Sequence[str] | None = None, *, transport: Transport | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    namespace = TopicNamespace(args.site, args.area, args.line)

    if args.command == "simulate":
        stats = run_simulator(
            broker=args.broker,
            port=args.port,
            subset=args.subset,
            split=args.split,
            raw_dir=args.raw_dir,
            config=SimulatorConfig(
                cycles_per_second=args.speed,
                seed=args.seed,
                random_start=not args.no_random_start,
                noise_std=args.noise,
                drop_rate=args.drop_rate,
                outlier_rate=args.outlier_rate,
                duplicate_rate=args.duplicate_rate,
                qos=args.qos,
            ),
            namespace=namespace,
            units=args.units,
            max_messages=args.max_messages,
            transport=transport,
        )
        print(json.dumps(stats.as_dict()))
        return 0

    config = ProcessorConfig(
        window=args.window,
        predict_every=args.predict_every,
        min_history=args.min_history,
        thresholds=RiskThresholds(critical=args.critical, high=args.high, medium=args.medium),
        model_version=args.model_version,
        subscribe_filter=topic_filter(
            TopicKind.TELEMETRY, site=args.site, area=args.area, line=args.line
        ),
        qos=args.qos,
    )
    metrics = run_processor(
        broker=args.broker,
        port=args.port,
        predictor=load_predictor(args.predictor),
        config=config,
        duration=args.duration,
        transport=transport,
    )
    print(json.dumps(metrics.snapshot()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
