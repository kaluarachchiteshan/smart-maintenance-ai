from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from smart_maintenance.cmms.kpis import (
    TimeWindow,
    backlog,
    kpi_report,
    kpis_by_asset,
    maintenance_costs,
    planned_ratio,
    reliability,
)
from smart_maintenance.cmms.models import (
    FailureEvent,
    WorkOrderPriority,
    WorkOrderType,
)
from smart_maintenance.cmms.workorders import assign, cancel, complete, create_work_order, start

START = datetime(2026, 1, 1)
END = datetime(2026, 1, 11)  # 240 hours
WINDOW = TimeWindow(START, END)


@pytest.fixture
def failures(session, plant):
    a1, a2, _ = plant.assets
    session.add_all(
        [
            FailureEvent(asset=a1, occurred_at=START + timedelta(days=1), downtime_hours=10),
            FailureEvent(asset=a1, occurred_at=START + timedelta(days=5), downtime_hours=20),
            FailureEvent(
                asset=a2,
                occurred_at=START + timedelta(days=2),
                repaired_at=START + timedelta(days=2, hours=6),
            ),
            # Outside the window: ignored.
            FailureEvent(asset=a2, occurred_at=END, downtime_hours=99),
            FailureEvent(asset=a2, occurred_at=START - timedelta(hours=1), downtime_hours=99),
        ]
    )
    session.flush()
    return plant


def test_time_window():
    assert WINDOW.hours == 240
    with pytest.raises(ValueError):
        TimeWindow(END, START)
    last = TimeWindow.last_days(7, end=END)
    assert last.start == END - timedelta(days=7)


def test_asset_reliability(session, failures):
    r = reliability(session, WINDOW, failures.assets[0].id)
    assert r.failures == 2
    assert r.exposure_hours == 240
    assert r.downtime_hours == 30
    assert r.operating_hours == 210
    assert r.mtbf_hours == pytest.approx(105)
    assert r.mttr_hours == pytest.approx(15)
    assert r.availability == pytest.approx(105 / 120)


def test_derived_downtime(session, failures):
    r = reliability(session, WINDOW, failures.assets[1].id)
    assert r.failures == 1
    assert r.mttr_hours == pytest.approx(6)
    assert r.mtbf_hours == pytest.approx(234)


def test_no_failures(session, failures):
    r = reliability(session, WINDOW, failures.assets[2].id)
    assert r.failures == 0
    assert r.mtbf_hours is None and r.mttr_hours is None
    assert r.availability == 1.0


def test_fleet_reliability(session, failures):
    r = reliability(session, WINDOW)
    assert r.failures == 3
    assert r.exposure_hours == 720
    assert r.downtime_hours == 36
    assert r.mtbf_hours == pytest.approx(684 / 3)
    assert r.mttr_hours == pytest.approx(12)
    assert r.availability == pytest.approx(228 / 240)


def test_exposure_clipped_to_install_date(session, plant):
    plant.assets[0].install_date = date(2026, 1, 6)
    plant.assets[1].install_date = date(2027, 1, 1)
    assert reliability(session, WINDOW, plant.assets[0].id).exposure_hours == 120
    r = reliability(session, WINDOW, plant.assets[1].id)
    assert r.exposure_hours == 0
    assert r.availability is None


def test_unrepaired_failure_has_no_mttr(session, plant):
    session.add(FailureEvent(asset=plant.assets[0], occurred_at=START + timedelta(days=1)))
    session.flush()
    r = reliability(session, WINDOW, plant.assets[0].id)
    assert r.failures == 1
    assert r.mtbf_hours == 240
    assert r.mttr_hours is None
    assert r.availability is None


@pytest.fixture
def work(session, plant):
    """Two completed, one cancelled and three active work orders."""
    a1, a2, _ = plant.assets
    t = START + timedelta(days=1)

    def done(asset, wo_type, hours, parts_cost):
        wo = create_work_order(session, asset, "done", wo_type=wo_type, now=t)
        assign(session, wo, plant.mech)
        start(session, wo, now=t)
        complete(session, wo, hours, now=t + timedelta(hours=hours))
        wo.parts_cost = parts_cost
        return wo

    done(a1, WorkOrderType.CORRECTIVE, 2, 100.0)  # labour 80
    done(a2, WorkOrderType.PREDICTIVE, 5, 300.0)  # labour 200
    cancel(session, create_work_order(session, a1, "dropped", now=t))
    create_work_order(
        session,
        a1,
        "late",
        priority=WorkOrderPriority.CRITICAL,
        wo_type=WorkOrderType.PREVENTIVE,
        due_date=START + timedelta(days=3),
        now=t,
    )
    create_work_order(session, a1, "ok", priority=WorkOrderPriority.HIGH, now=t)
    create_work_order(
        session, a2, "future", priority=WorkOrderPriority.LOW, now=END + timedelta(days=1)
    )
    session.flush()
    return plant


def test_backlog(session, work):
    b = backlog(session, as_of=END)
    assert b.by_priority == {
        WorkOrderPriority.CRITICAL: 1,
        WorkOrderPriority.HIGH: 1,
        WorkOrderPriority.MEDIUM: 0,
        WorkOrderPriority.LOW: 0,
    }
    assert b.total == 2
    assert b.overdue == 1
    assert backlog(session, as_of=END + timedelta(days=2)).total == 3
    assert backlog(session, as_of=END, asset_id=work.assets[1].id).total == 0


def test_costs(session, work):
    c = maintenance_costs(session, WINDOW)
    assert c.work_orders == 2
    assert c.labour_cost == 280.0
    assert c.parts_cost == 400.0
    assert c.total_cost == 680.0
    assert c.by_type[WorkOrderType.CORRECTIVE] == 180.0
    assert c.by_type[WorkOrderType.PREDICTIVE] == 500.0
    assert c.by_type[WorkOrderType.PREVENTIVE] == 0.0
    assert maintenance_costs(session, WINDOW, work.assets[1].id).total_cost == 500.0
    later = TimeWindow(END, END + timedelta(days=5))
    assert maintenance_costs(session, later).work_orders == 0


def test_planned_ratio(session, work):
    p = planned_ratio(session, WINDOW)
    # predictive + preventive planned; corrective done + corrective "ok" unplanned.
    assert (p.planned, p.unplanned) == (2, 2)
    assert p.ratio == 0.5
    assert planned_ratio(session, WINDOW, work.assets[1].id).ratio == 1.0
    empty = TimeWindow(START - timedelta(days=30), START)
    assert planned_ratio(session, empty).ratio is None


def test_kpi_report_and_by_asset(session, work):
    report = kpi_report(session, WINDOW)
    assert report.window is WINDOW
    assert report.backlog.total == 2
    assert report.costs.total_cost == 680.0
    per_asset = kpis_by_asset(session, WINDOW)
    assert list(per_asset) == ["ENG-001", "ENG-002", "ENG-003"]
    assert per_asset["ENG-002"].costs.total_cost == 500.0
    assert per_asset["ENG-003"].reliability.availability == 1.0
    assert per_asset["ENG-003"].planned.ratio is None
