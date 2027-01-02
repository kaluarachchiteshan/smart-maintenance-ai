from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from smart_maintenance.stream.messages import (
    SENSOR_COLUMNS,
    TelemetryMessage,
    TopicKind,
    TopicNamespace,
    parse_topic,
)
from smart_maintenance.stream.simulator import FleetSimulator, SimulatorConfig
from smart_maintenance.stream.transport import InMemoryTransport


def _payloads(bus: InMemoryTransport) -> list[str]:
    return [m.payload for m in bus.published]


def _simulate(fleet, clock, **config):
    bus = InMemoryTransport(history_limit=None)
    sim = FleetSimulator(fleet, bus, SimulatorConfig(cycles_per_second=0, **config), clock=clock)
    return sim, bus


def test_assets_and_topics(fleet, clock):
    ns = TopicNamespace("colombo", "mro", "line-1")
    bus = InMemoryTransport()
    sim = FleetSimulator(fleet, bus, SimulatorConfig(random_start=False), namespace=ns, clock=clock)
    assert sim.asset_codes == ["ENG-001", "ENG-002", "ENG-003"]
    sent = sim.step()
    assert [m.asset_code for m in sent] == sim.asset_codes
    assert all(m.cycle == 1 for m in sent)
    parts = parse_topic(bus.published[0].topic)
    assert parts.namespace == ns
    assert parts.kind is TopicKind.TELEMETRY
    assert parts.asset_code == "ENG-001"


def test_replays_exact_values_without_noise(fleet, clock):
    sim, bus = _simulate(fleet, clock, random_start=False)
    sim.run()
    assert sim.finished
    assert sim.stats.published == len(fleet)
    first = TelemetryMessage.from_json(bus.published[0].payload)
    expected = fleet.iloc[0]
    for col in SENSOR_COLUMNS:
        assert first.sensors[col] == pytest.approx(round(expected[col], 4))


def test_every_engine_reports_increasing_cycles_until_exhausted(fleet, clock):
    sim, bus = _simulate(fleet, clock, random_start=False)
    sim.run()
    by_asset: dict[str, list[int]] = {}
    for payload in _payloads(bus):
        msg = TelemetryMessage.from_json(payload)
        by_asset.setdefault(msg.asset_code, []).append(msg.cycle)
    assert {k: len(v) for k, v in by_asset.items()} == {"ENG-001": 30, "ENG-002": 40, "ENG-003": 25}
    assert all(v == sorted(v) for v in by_asset.values())
    assert sim.stats.ticks == 40
    assert sim.stats.finished_assets == 3


def test_same_seed_same_stream(fleet):
    def fixed():
        return datetime(2026, 1, 1, tzinfo=UTC)

    cfg = {"noise_std": 0.5, "drop_rate": 0.1, "outlier_rate": 0.05, "duplicate_rate": 0.05}
    runs = []
    for seed in (7, 7, 8):
        sim, bus = _simulate(fleet, fixed, seed=seed, **cfg)
        sim.run()
        runs.append((_payloads(bus), sim.start_cycles, sim.stats.as_dict()))
    assert runs[0] == runs[1]
    assert runs[0][0] != runs[2][0]


def test_random_start_offsets(fleet_factory, clock):
    fleet = fleet_factory({u: 200 for u in range(1, 11)})
    sim, _ = _simulate(fleet, clock, seed=3, max_start_fraction=0.5)
    starts = list(sim.start_cycles.values())
    assert len(set(starts)) > 1, "engines should be at different life stages"
    assert all(1 <= s <= 100 for s in starts)

    sim0, _ = _simulate(fleet, clock, random_start=False)
    assert set(sim0.start_cycles.values()) == {1}


def test_noise_perturbs_sensors_but_not_constant_channels(fleet_factory, clock):
    fleet = fleet_factory({1: 300})
    clean, clean_bus = _simulate(fleet, clock, random_start=False)
    noisy, noisy_bus = _simulate(fleet, clock, random_start=False, noise_std=1.0, seed=1)
    clean.run()
    noisy.run()
    a = [TelemetryMessage.from_json(p) for p in _payloads(clean_bus)]
    b = [TelemetryMessage.from_json(p) for p in _payloads(noisy_bus)]
    diff = np.array([y.sensors["s_2"] - x.sensors["s_2"] for x, y in zip(a, b, strict=True)])
    std = fleet["s_2"].std(ddof=0)
    assert abs(diff.mean()) < 0.3 * std
    assert diff.std() == pytest.approx(std, rel=0.2)
    assert all(y.sensors["s_1"] == x.sensors["s_1"] for x, y in zip(a, b, strict=True))


def test_dropout_rate(fleet_factory, clock):
    fleet = fleet_factory({u: 100 for u in range(1, 11)})
    sim, bus = _simulate(fleet, clock, random_start=False, drop_rate=0.2, seed=11)
    sim.run()
    assert sim.stats.published + sim.stats.dropped == 1000
    assert 150 <= sim.stats.dropped <= 250
    assert len(bus.published) == sim.stats.published


def test_outliers_are_large_spikes(fleet_factory, clock):
    fleet = fleet_factory({1: 500})
    clean, clean_bus = _simulate(fleet, clock, random_start=False)
    spiky, spiky_bus = _simulate(fleet, clock, random_start=False, outlier_rate=0.1, seed=5)
    clean.run()
    spiky.run()
    assert 25 <= spiky.stats.outliers <= 80
    std = fleet[SENSOR_COLUMNS].std(ddof=0)
    spikes = 0
    for pc, ps in zip(_payloads(clean_bus), _payloads(spiky_bus), strict=True):
        c, s = TelemetryMessage.from_json(pc), TelemetryMessage.from_json(ps)
        changed = [k for k in SENSOR_COLUMNS if s.sensors[k] != c.sensors[k]]
        assert len(changed) <= 1
        if changed:
            k = changed[0]
            assert abs(s.sensors[k] - c.sensors[k]) >= 7.9 * max(std[k], 1e-3) or std[k] == 0
            spikes += 1
    assert spikes == spiky.stats.outliers


def test_duplicates_are_redelivered(fleet, clock):
    sim, bus = _simulate(fleet, clock, random_start=False, duplicate_rate=0.5, seed=2)
    sim.run()
    assert sim.stats.duplicates > 0
    assert len(bus.published) == sim.stats.published + sim.stats.duplicates


def test_max_messages_is_exact(fleet, clock):
    sim, bus = _simulate(fleet, clock, random_start=False)
    stats = sim.run(max_messages=7)
    assert stats.published == 7 == len(bus.published)
    sim.run(max_messages=2)
    assert len(bus.published) == 9


def test_run_paces_with_sleep(fleet, clock):
    sleeps: list[float] = []
    bus = InMemoryTransport()
    sim = FleetSimulator(
        fleet, bus, SimulatorConfig(cycles_per_second=4), clock=clock, sleep=sleeps.append
    )
    sim.run(max_ticks=3)
    assert len(sleeps) == 2
    assert all(0 <= s <= 0.25 for s in sleeps)


def test_stop_from_subscriber(fleet, clock):
    bus = InMemoryTransport()
    sim = FleetSimulator(fleet, bus, SimulatorConfig(cycles_per_second=0), clock=clock)
    bus.subscribe("#", lambda t, p: sim.stop())
    sim.run()
    assert sim.stats.ticks == 1


def test_units_filter_and_missing_settings(fleet, clock):
    bus = InMemoryTransport()
    data = fleet.drop(columns=["setting_3"])
    sim = FleetSimulator(data, bus, units=[2], clock=clock)
    assert sim.asset_codes == ["ENG-002"]
    msg = sim.step()[0]
    assert msg.settings["setting_3"] == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"drop_rate": 1.5},
        {"outlier_rate": -0.1},
        {"cycles_per_second": -1},
        {"noise_std": -1},
        {"qos": 3},
    ],
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        SimulatorConfig(**kwargs)


def test_rejects_bad_frames(fleet):
    with pytest.raises(ValueError):
        FleetSimulator(fleet.drop(columns=["s_4"]), InMemoryTransport())
    with pytest.raises(ValueError):
        FleetSimulator(fleet, InMemoryTransport(), units=[99])
