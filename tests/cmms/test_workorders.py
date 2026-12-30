from __future__ import annotations

from datetime import timedelta

import pytest

from smart_maintenance.cmms.inventory import (
    InsufficientStockError,
    add_unreserved_line,
    reserve_part,
)
from smart_maintenance.cmms.models import (
    AssetStatus,
    WorkOrderPriority,
    WorkOrderSource,
    WorkOrderStatus,
    WorkOrderType,
)
from smart_maintenance.cmms.workorders import (
    TRANSITIONS,
    AssignmentError,
    InvalidTransitionError,
    assign,
    can_transition,
    cancel,
    complete,
    create_work_order,
    next_work_order_number,
    start,
    unassign,
)

from .conftest import NOW

S = WorkOrderStatus


@pytest.fixture
def wo(session, plant):
    return create_work_order(
        session, plant.assets[0], "Replace seal", required_skill="mechanical", now=NOW
    )


def _to_in_progress(session, wo, tech):
    assign(session, wo, tech)
    start(session, wo, now=NOW + timedelta(hours=1))
    return wo


def test_numbering_is_sequential_per_year(session, plant):
    assert next_work_order_number(session, 2026) == "WO-2026-00001"
    first = create_work_order(session, plant.assets[0], "a", now=NOW)
    second = create_work_order(session, plant.assets[1], "b", now=NOW)
    other_year = create_work_order(session, plant.assets[1], "c", now=NOW.replace(year=2027))
    assert first.number == "WO-2026-00001"
    assert second.number == "WO-2026-00002"
    assert other_year.number == "WO-2027-00001"
    assert next_work_order_number(session, 2026) == "WO-2026-00003"


def test_create_defaults(wo, plant):
    assert wo.status is S.OPEN
    assert wo.type is WorkOrderType.CORRECTIVE
    assert wo.priority is WorkOrderPriority.MEDIUM
    assert wo.source is WorkOrderSource.MANUAL
    assert wo.created_at == NOW
    assert wo.asset is plant.assets[0]
    assert wo in plant.assets[0].work_orders


def test_create_validation(session, plant):
    with pytest.raises(ValueError):
        create_work_order(session, plant.assets[0], "   ")
    with pytest.raises(ValueError):
        create_work_order(session, plant.assets[0], "x", estimated_hours=-1)


def test_transition_table_terminal_states():
    assert TRANSITIONS[S.COMPLETED] == frozenset()
    assert TRANSITIONS[S.CANCELLED] == frozenset()
    assert can_transition(S.OPEN, S.ASSIGNED)
    assert not can_transition(S.OPEN, S.IN_PROGRESS)
    assert not can_transition(S.OPEN, S.COMPLETED)


def test_happy_path(session, plant, wo):
    assign(session, wo, plant.mech)
    assert wo.status is S.ASSIGNED and wo.technician is plant.mech
    start(session, wo, now=NOW + timedelta(hours=2))
    assert wo.status is S.IN_PROGRESS and wo.started_at == NOW + timedelta(hours=2)
    plant.assets[0].status = AssetStatus.DOWN
    complete(session, wo, 2.5, now=NOW + timedelta(hours=5), notes="done")
    assert wo.status is S.COMPLETED
    assert wo.actual_hours == 2.5
    assert wo.labour_cost == 100.0  # 2.5 h * 40
    assert wo.completed_at == NOW + timedelta(hours=5)
    assert wo.notes == "done"
    assert plant.assets[0].status is AssetStatus.OPERATIONAL
    assert not wo.is_active


def test_complete_can_keep_asset_status(session, plant, wo):
    plant.assets[0].status = AssetStatus.DEGRADED
    _to_in_progress(session, wo, plant.mech)
    complete(session, wo, 1, restore_asset=False)
    assert plant.assets[0].status is AssetStatus.DEGRADED


def test_reassign_and_unassign(session, plant):
    wo = create_work_order(session, plant.assets[0], "Generic")
    assign(session, wo, plant.mech)
    assign(session, wo, plant.elec)
    assert wo.technician is plant.elec
    unassign(session, wo)
    assert wo.status is S.OPEN and wo.technician is None
    with pytest.raises(InvalidTransitionError):
        unassign(session, wo)


def test_assign_skill_mismatch(session, plant, wo):
    with pytest.raises(AssignmentError, match="mechanical"):
        assign(session, wo, plant.elec)
    assert wo.status is S.OPEN and wo.technician is None


def test_assign_inactive_technician(session, plant, wo):
    with pytest.raises(AssignmentError, match="not active"):
        assign(session, wo, plant.inactive)


def test_start_requires_assignment(session, wo):
    with pytest.raises(InvalidTransitionError) as excinfo:
        start(session, wo)
    assert excinfo.value.current is S.OPEN
    assert excinfo.value.target is S.IN_PROGRESS


def test_complete_requires_in_progress(session, plant, wo):
    assign(session, wo, plant.mech)
    with pytest.raises(InvalidTransitionError):
        complete(session, wo, 1)


def test_complete_rejects_negative_hours(session, plant, wo):
    _to_in_progress(session, wo, plant.mech)
    with pytest.raises(ValueError):
        complete(session, wo, -1)
    assert wo.status is S.IN_PROGRESS


def test_cannot_assign_in_progress(session, plant, wo):
    _to_in_progress(session, wo, plant.mech)
    with pytest.raises(InvalidTransitionError):
        assign(session, wo, plant.mech)


@pytest.mark.parametrize("terminal", ["complete", "cancel"])
def test_terminal_states_are_final(session, plant, wo, terminal):
    _to_in_progress(session, wo, plant.mech)
    if terminal == "complete":
        complete(session, wo, 1)
    else:
        cancel(session, wo)
    for action in (
        lambda: assign(session, wo, plant.mech),
        lambda: start(session, wo),
        lambda: complete(session, wo, 1),
        lambda: cancel(session, wo),
        lambda: unassign(session, wo),
    ):
        with pytest.raises(InvalidTransitionError):
            action()


@pytest.mark.parametrize("stage", ["open", "assigned", "in_progress"])
def test_cancel_from_active_states_releases_parts(session, plant, wo, stage):
    part = plant.parts["HPC-BLADE"]
    reserve_part(session, wo, part, 3)
    if stage in ("assigned", "in_progress"):
        assign(session, wo, plant.mech)
    if stage == "in_progress":
        start(session, wo)
    cancel(session, wo, reason="engine retired")
    assert wo.status is S.CANCELLED
    assert part.quantity_reserved == 0
    assert part.quantity_on_hand == 10
    assert "engine retired" in wo.notes


def test_complete_consumes_parts_and_costs(session, plant, wo):
    blades, filters = plant.parts["HPC-BLADE"], plant.parts["FLT-OIL"]
    reserve_part(session, wo, blades, 2)
    add_unreserved_line(wo, filters, 4)
    _to_in_progress(session, wo, plant.mech)
    complete(session, wo, 3)
    assert wo.parts_cost == 220.0  # 2 * 100 + 4 * 5
    assert wo.labour_cost == 120.0
    assert wo.total_cost == 340.0
    assert blades.quantity_on_hand == 8 and blades.quantity_reserved == 0
    assert filters.quantity_on_hand == 26
    assert all(line.consumed for line in wo.parts)


def test_complete_is_atomic_on_stock_shortage(session, plant, wo):
    blades, seals = plant.parts["HPC-BLADE"], plant.parts["SEAL-LAB"]
    reserve_part(session, wo, blades, 2)
    add_unreserved_line(wo, seals, 5)
    _to_in_progress(session, wo, plant.mech)
    with pytest.raises(InsufficientStockError):
        complete(session, wo, 3)
    assert wo.status is S.IN_PROGRESS
    assert blades.quantity_on_hand == 10 and blades.quantity_reserved == 2
    assert seals.quantity_on_hand == 1
    assert wo.labour_cost == 0.0
