from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, StatementError

from smart_maintenance.cmms.models import (
    ACTIVE_STATUSES,
    PLANNED_TYPES,
    PRIORITY_RANK,
    Asset,
    AssetStatus,
    FailureEvent,
    SparePart,
    WorkOrder,
    WorkOrderPriority,
    WorkOrderSource,
    WorkOrderStatus,
    WorkOrderType,
)


def test_hierarchy_navigation(session, plant):
    asset = session.scalar(select(Asset).where(Asset.unit_id == 2))
    assert asset.line.area.site.name == "Test Site"
    assert [a.code for a in plant.line.assets] == ["ENG-001", "ENG-002", "ENG-003"]
    assert asset.status is AssetStatus.OPERATIONAL


def test_enums_stored_by_value(session, plant):
    wo = WorkOrder(
        number="WO-2026-00001",
        asset=plant.assets[0],
        title="t",
        type=WorkOrderType.PREDICTIVE,
        priority=WorkOrderPriority.HIGH,
        source=WorkOrderSource.AI,
    )
    session.add(wo)
    session.flush()
    raw = session.execute(text("SELECT type, priority, status, source FROM cmms_work_orders"))
    assert tuple(raw.one()) == ("predictive", "high", "open", "ai")
    assert wo.created_at is not None
    assert wo.is_active


def test_asset_code_unique(session, plant):
    session.add(Asset(code="ENG-001", name="dup", line=plant.line))
    with pytest.raises(IntegrityError):
        session.flush()


def test_asset_criticality_checked(session, plant):
    session.add(Asset(code="ENG-999", name="bad", criticality=9, line=plant.line))
    with pytest.raises(IntegrityError):
        session.flush()


def test_invalid_enum_value_rejected(session, plant):
    session.add(Asset(code="ENG-998", name="bad", status="exploded", line=plant.line))
    with pytest.raises(StatementError):
        session.flush()


def test_technician_skills_case_insensitive(plant):
    assert plant.mech.has_skill("borescope")
    assert plant.mech.has_skill(" MECHANICAL ")
    assert not plant.mech.has_skill("electrical")


def test_spare_part_available_and_constraints(session, plant):
    part = plant.parts["HPC-BLADE"]
    part.quantity_reserved = 3
    assert part.quantity_available == 7
    part.quantity_reserved = 11
    with pytest.raises(IntegrityError):
        session.flush()


def test_negative_stock_rejected(session):
    session.add(SparePart(sku="X", name="x", quantity_on_hand=-1))
    with pytest.raises(IntegrityError):
        session.flush()


def test_work_order_notes_and_cost(plant):
    wo = WorkOrder(labour_cost=10.0, parts_cost=5.5)
    wo.add_note("a")
    wo.add_note("b")
    assert wo.notes == "a\nb"
    assert wo.total_cost == 15.5


def test_failure_event_effective_downtime(plant):
    t0 = datetime(2026, 1, 1)
    explicit = FailureEvent(asset=plant.assets[0], occurred_at=t0, downtime_hours=3.0)
    derived = FailureEvent(
        asset=plant.assets[0], occurred_at=t0, repaired_at=t0 + timedelta(hours=10)
    )
    open_event = FailureEvent(asset=plant.assets[0], occurred_at=t0)
    assert explicit.effective_downtime_hours == 3.0
    assert derived.effective_downtime_hours == 10.0
    assert open_event.effective_downtime_hours is None


def test_constants():
    assert WorkOrderStatus.COMPLETED not in ACTIVE_STATUSES
    assert WorkOrderType.CORRECTIVE not in PLANNED_TYPES
    assert PRIORITY_RANK[WorkOrderPriority.CRITICAL] > PRIORITY_RANK[WorkOrderPriority.LOW]
