from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from sqlalchemy import func, select

from smart_maintenance.cmms.auto import DEFAULT_FAILURE_MODE_PARTS, Prediction, generate_work_orders
from smart_maintenance.cmms.db import init_db, make_engine, make_session_factory
from smart_maintenance.cmms.kpis import TimeWindow, kpi_report
from smart_maintenance.cmms.models import (
    Asset,
    FailureEvent,
    Site,
    SparePart,
    Technician,
    WorkOrder,
    WorkOrderStatus,
)
from smart_maintenance.cmms.seed import DEMO_SITE_NAME, seed_demo_plant

NOW = datetime(2026, 6, 1)


def _snapshot(n_engines: int = 30, seed: int = 7):
    engine = make_engine("sqlite://")
    init_db(engine)
    with make_session_factory(engine)() as session:
        seed_demo_plant(session, n_engines, seed=seed, now=NOW)
        assets = [
            (a.code, a.criticality, a.install_date, a.status)
            for a in session.scalars(select(Asset).order_by(Asset.id))
        ]
        events = [
            (e.asset_id, e.occurred_at, e.downtime_hours)
            for e in session.scalars(select(FailureEvent).order_by(FailureEvent.id))
        ]
        wos = [
            (w.number, w.labour_cost, w.status)
            for w in session.scalars(select(WorkOrder).order_by(WorkOrder.id))
        ]
    engine.dispose()
    return assets, events, wos


def test_seed_structure(session):
    result = seed_demo_plant(session, now=NOW)
    site = session.scalar(select(Site))
    assert site.name == DEMO_SITE_NAME
    assert (result.areas, result.lines, result.assets) == (2, 4, 100)
    assert len(site.areas) == 2
    assert sum(len(area.lines) for area in site.areas) == 4
    assert result.technicians == session.scalar(select(func.count(Technician.id))) == 8
    assert result.spare_parts == session.scalar(select(func.count(SparePart.id))) >= 12
    codes = list(session.scalars(select(Asset.code).order_by(Asset.unit_id)))
    assert codes[0] == "ENG-001" and codes[-1] == "ENG-100"
    units = list(session.scalars(select(Asset.unit_id).order_by(Asset.unit_id)))
    assert units == list(range(1, 101))
    skills = {s for t in session.scalars(select(Technician)) for s in t.skills}
    assert {"mechanical", "electrical", "vibration", "borescope"} <= skills


def test_seed_history(session):
    result = seed_demo_plant(session, n_engines=60, now=NOW)
    assert result.failure_events == session.scalar(select(func.count(FailureEvent.id))) > 0
    assert result.work_orders == session.scalar(select(func.count(WorkOrder.id)))
    completed = session.scalar(
        select(func.count(WorkOrder.id)).where(WorkOrder.status == WorkOrderStatus.COMPLETED)
    )
    assert completed > result.failure_events
    for event in session.scalars(select(FailureEvent)):
        assert event.work_order.status is WorkOrderStatus.COMPLETED
        assert event.repaired_at > event.occurred_at


def test_seed_makes_kpis_non_empty(session):
    seed_demo_plant(session, n_engines=50, now=NOW)
    report = kpi_report(session, TimeWindow(NOW - timedelta(days=365), NOW))
    assert report.reliability.failures > 0
    assert report.reliability.mtbf_hours > 0
    assert 0 < report.reliability.availability < 1
    assert report.costs.total_cost > 0
    assert report.planned.ratio is not None and 0 < report.planned.ratio < 1
    assert report.backlog.total > 0


def test_seed_is_deterministic():
    assert _snapshot() == _snapshot()
    assert _snapshot(seed=1) != _snapshot(seed=2)


def test_seed_parts_cover_failure_mode_catalogue(session):
    seed_demo_plant(session, n_engines=10, now=NOW)
    skus = set(session.scalars(select(SparePart.sku)))
    for recommendations in DEFAULT_FAILURE_MODE_PARTS.values():
        assert {sku for sku, _ in recommendations} <= skus


def test_seeded_plant_supports_auto_generation(session):
    seed_demo_plant(session, n_engines=10, now=NOW)
    predictions = [
        Prediction(unit_id=3, rul_mean=25, rul_lower=12, rul_upper=40, failure_mode="bearing_wear")
    ]
    [wo] = generate_work_orders(session, predictions, now=NOW).created
    assert {line.part.sku for line in wo.parts} == {"BRG-MAIN", "BRG-ROLLER", "SEAL-OIL", "FLT-OIL"}


def test_seed_rejects_bad_input(session):
    with pytest.raises(ValueError):
        seed_demo_plant(session, n_engines=0)
    seed_demo_plant(session, n_engines=5, now=NOW)
    with pytest.raises(ValueError, match="already seeded"):
        seed_demo_plant(session, n_engines=5, now=NOW)


def test_small_plant(session):
    result = seed_demo_plant(session, n_engines=1, now=NOW)
    assert result.assets == 1
    assert result.failure_events == 1


def test_catalogue_covers_procedure_parts(session):
    from smart_maintenance.cmms.seed import _PARTS

    skus = [p[0] for p in _PARTS]
    assert len(skus) == len(set(skus)) == 21
    for sku in ("HPC-WASH", "FAN-SHIM", "FLT-FUEL", "VLV-BLEED", "SEAL-BSC", "LOTO-KIT"):
        assert sku in skus
