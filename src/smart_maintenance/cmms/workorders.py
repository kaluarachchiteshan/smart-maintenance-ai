"""Work-order lifecycle services with an explicit status state machine.

Allowed transitions::

    open ---------> assigned ------> in_progress ------> completed
      |  <-unassign-   |                  |
      v                v                  v
    cancelled <--------+------------------+

``completed`` and ``cancelled`` are terminal.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from smart_maintenance.cmms.db import utcnow
from smart_maintenance.cmms.inventory import InsufficientStockError, consume_line, release_line
from smart_maintenance.cmms.models import (
    Asset,
    AssetStatus,
    Technician,
    WorkOrder,
    WorkOrderPriority,
    WorkOrderSource,
    WorkOrderStatus,
    WorkOrderType,
)

__all__ = [
    "TRANSITIONS",
    "AssignmentError",
    "InvalidTransitionError",
    "WorkOrderError",
    "assign",
    "can_transition",
    "cancel",
    "complete",
    "create_work_order",
    "next_work_order_number",
    "start",
    "unassign",
]

S = WorkOrderStatus

#: Legal status transitions.
TRANSITIONS: dict[WorkOrderStatus, frozenset[WorkOrderStatus]] = {
    S.OPEN: frozenset({S.ASSIGNED, S.CANCELLED}),
    S.ASSIGNED: frozenset({S.ASSIGNED, S.OPEN, S.IN_PROGRESS, S.CANCELLED}),
    S.IN_PROGRESS: frozenset({S.COMPLETED, S.CANCELLED}),
    S.COMPLETED: frozenset(),
    S.CANCELLED: frozenset(),
}


class WorkOrderError(Exception):
    """Base class for work-order service errors."""


class InvalidTransitionError(WorkOrderError):
    """Raised when a status change is not allowed by the state machine."""

    def __init__(self, work_order: WorkOrder, target: WorkOrderStatus) -> None:
        self.number = work_order.number
        self.current = WorkOrderStatus(work_order.status)
        self.target = target
        super().__init__(
            f"Work order {work_order.number}: cannot go from {self.current} to {target}"
        )


class AssignmentError(WorkOrderError):
    """Raised when a technician cannot be assigned to a work order."""


def can_transition(current: WorkOrderStatus, target: WorkOrderStatus) -> bool:
    """Return whether ``current -> target`` is a legal transition."""
    return target in TRANSITIONS[WorkOrderStatus(current)]


def _transition(work_order: WorkOrder, target: WorkOrderStatus) -> None:
    if not can_transition(work_order.status, target):
        raise InvalidTransitionError(work_order, target)
    work_order.status = target


def next_work_order_number(session: Session, year: int | None = None) -> str:
    """Return the next free number of the form ``WO-<year>-<5-digit sequence>``."""
    year = year if year is not None else utcnow().year
    prefix = f"WO-{year}-"
    last = session.scalar(
        select(WorkOrder.number)
        .where(WorkOrder.number.like(f"{prefix}%"))
        .order_by(WorkOrder.number.desc())
        .limit(1)
    )
    seq = int(last.removeprefix(prefix)) + 1 if last else 1
    return f"{prefix}{seq:05d}"


def create_work_order(
    session: Session,
    asset: Asset,
    title: str,
    *,
    description: str = "",
    wo_type: WorkOrderType = WorkOrderType.CORRECTIVE,
    priority: WorkOrderPriority = WorkOrderPriority.MEDIUM,
    source: WorkOrderSource = WorkOrderSource.MANUAL,
    due_date: datetime | None = None,
    required_skill: str | None = None,
    estimated_hours: float | None = None,
    predicted_rul: float | None = None,
    rul_lower: float | None = None,
    rul_upper: float | None = None,
    failure_mode: str | None = None,
    notes: str | None = None,
    now: datetime | None = None,
) -> WorkOrder:
    """Create and persist an ``open`` work order with the next sequential number."""
    if not title.strip():
        raise ValueError("title must not be empty")
    if estimated_hours is not None and estimated_hours < 0:
        raise ValueError("estimated_hours must be non-negative")
    created_at = now or utcnow()
    work_order = WorkOrder(
        number=next_work_order_number(session, created_at.year),
        asset=asset,
        title=title.strip(),
        description=description,
        type=wo_type,
        priority=priority,
        status=WorkOrderStatus.OPEN,
        source=source,
        due_date=due_date,
        required_skill=required_skill,
        estimated_hours=estimated_hours,
        predicted_rul=predicted_rul,
        rul_lower=rul_lower,
        rul_upper=rul_upper,
        failure_mode=failure_mode,
        notes=notes,
        created_at=created_at,
        labour_cost=0.0,
        parts_cost=0.0,
    )
    session.add(work_order)
    session.flush()
    return work_order


def assign(session: Session, work_order: WorkOrder, technician: Technician) -> WorkOrder:
    """Assign (or reassign) a technician.

    Raises:
        InvalidTransitionError: if the work order is not ``open`` or ``assigned``.
        AssignmentError: if the technician is inactive or lacks the required skill.
    """
    if not can_transition(work_order.status, WorkOrderStatus.ASSIGNED):
        raise InvalidTransitionError(work_order, WorkOrderStatus.ASSIGNED)
    if not technician.active:
        raise AssignmentError(f"Technician {technician.name} is not active")
    if work_order.required_skill and not technician.has_skill(work_order.required_skill):
        raise AssignmentError(
            f"Technician {technician.name} lacks required skill '{work_order.required_skill}'"
        )
    work_order.technician = technician
    _transition(work_order, WorkOrderStatus.ASSIGNED)
    session.flush()
    return work_order


def unassign(session: Session, work_order: WorkOrder) -> WorkOrder:
    """Return an ``assigned`` work order to the ``open`` pool."""
    _transition(work_order, WorkOrderStatus.OPEN)
    work_order.technician = None
    session.flush()
    return work_order


def start(session: Session, work_order: WorkOrder, *, now: datetime | None = None) -> WorkOrder:
    """Begin work on an ``assigned`` work order."""
    _transition(work_order, WorkOrderStatus.IN_PROGRESS)
    work_order.started_at = now or utcnow()
    session.flush()
    return work_order


def complete(
    session: Session,
    work_order: WorkOrder,
    actual_hours: float,
    *,
    now: datetime | None = None,
    notes: str | None = None,
    restore_asset: bool = True,
) -> WorkOrder:
    """Close an ``in_progress`` work order.

    Records the actual hours, computes the labour cost from the technician's hourly
    rate, issues every part line from stock and accumulates the parts cost. When
    ``restore_asset`` is true, the asset returns to ``operational``.

    Raises:
        InvalidTransitionError: if the work order is not ``in_progress``.
        InsufficientStockError: if an unreserved part line cannot be covered; nothing
            is changed in that case.
        ValueError: if ``actual_hours`` is negative.
    """
    if not can_transition(work_order.status, WorkOrderStatus.COMPLETED):
        raise InvalidTransitionError(work_order, WorkOrderStatus.COMPLETED)
    if actual_hours < 0:
        raise ValueError("actual_hours must be non-negative")

    # Validate stock for all unreserved lines up front so completion is all-or-nothing.
    demand: dict[int, int] = {}
    for line in work_order.parts:
        if not line.reserved and not line.consumed:
            demand[id(line.part)] = demand.get(id(line.part), 0) + line.quantity
            if line.part.quantity_available < demand[id(line.part)]:
                raise InsufficientStockError(
                    line.part, demand[id(line.part)], line.part.quantity_available
                )

    parts_cost = sum(consume_line(line) for line in work_order.parts)
    rate = work_order.technician.hourly_rate if work_order.technician else 0.0

    work_order.actual_hours = actual_hours
    work_order.labour_cost = round(actual_hours * rate, 2)
    work_order.parts_cost = round((work_order.parts_cost or 0.0) + parts_cost, 2)
    work_order.completed_at = now or utcnow()
    if notes:
        work_order.add_note(notes)
    if restore_asset:
        work_order.asset.status = AssetStatus.OPERATIONAL
    _transition(work_order, WorkOrderStatus.COMPLETED)
    session.flush()
    return work_order


def cancel(session: Session, work_order: WorkOrder, *, reason: str | None = None) -> WorkOrder:
    """Cancel a non-terminal work order and release its part reservations."""
    _transition(work_order, WorkOrderStatus.CANCELLED)
    for line in work_order.parts:
        release_line(line)
    if reason:
        work_order.add_note(f"Cancelled: {reason}")
    session.flush()
    return work_order
