"""Reliability and maintenance KPIs computed over a time window.

Definitions (per asset or for the whole fleet):

* exposure hours - calendar hours in the window since the asset was installed;
* operating hours - exposure hours minus downtime from failures in the window;
* MTBF = operating hours / number of failures;
* MTTR = total repair downtime / number of repaired failures;
* availability = MTBF / (MTBF + MTTR) (1.0 when there were no failures);
* planned ratio = (predictive + preventive) / all non-cancelled work orders.

All functions are read-only queries over the session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from smart_maintenance.cmms.db import utcnow
from smart_maintenance.cmms.models import (
    ACTIVE_STATUSES,
    PLANNED_TYPES,
    Asset,
    FailureEvent,
    WorkOrder,
    WorkOrderPriority,
    WorkOrderStatus,
    WorkOrderType,
)

__all__ = [
    "BacklogSummary",
    "CostSummary",
    "MaintenanceKPIs",
    "PlannedRatio",
    "ReliabilityKPIs",
    "TimeWindow",
    "backlog",
    "kpi_report",
    "kpis_by_asset",
    "maintenance_costs",
    "planned_ratio",
    "reliability",
]


@dataclass(frozen=True, slots=True)
class TimeWindow:
    """Half-open interval ``[start, end)`` of naive UTC datetimes."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError("TimeWindow.end must be after start")

    @classmethod
    def last_days(cls, days: int, end: datetime | None = None) -> TimeWindow:
        """Window covering the ``days`` days up to ``end`` (default: now)."""
        end = end or utcnow()
        return cls(end - timedelta(days=days), end)

    @property
    def hours(self) -> float:
        """Length of the window in hours."""
        return (self.end - self.start).total_seconds() / 3600.0


@dataclass(frozen=True, slots=True)
class ReliabilityKPIs:
    """Failure-based reliability indicators."""

    failures: int
    exposure_hours: float
    downtime_hours: float
    operating_hours: float
    mtbf_hours: float | None
    mttr_hours: float | None
    availability: float | None


@dataclass(frozen=True, slots=True)
class BacklogSummary:
    """Active work orders by priority."""

    by_priority: dict[WorkOrderPriority, int]
    overdue: int

    @property
    def total(self) -> int:
        """Number of active work orders."""
        return sum(self.by_priority.values())


@dataclass(frozen=True, slots=True)
class CostSummary:
    """Cost of work orders completed in the window."""

    work_orders: int
    labour_cost: float
    parts_cost: float
    by_type: dict[WorkOrderType, float] = field(default_factory=dict)

    @property
    def total_cost(self) -> float:
        """Labour plus parts."""
        return round(self.labour_cost + self.parts_cost, 2)


@dataclass(frozen=True, slots=True)
class PlannedRatio:
    """Planned (predictive + preventive) versus unplanned (corrective) work."""

    planned: int
    unplanned: int

    @property
    def ratio(self) -> float | None:
        """Share of planned work orders, or ``None`` when there are none."""
        total = self.planned + self.unplanned
        return self.planned / total if total else None


@dataclass(frozen=True, slots=True)
class MaintenanceKPIs:
    """All KPIs for one scope (an asset or the fleet)."""

    window: TimeWindow
    reliability: ReliabilityKPIs
    backlog: BacklogSummary
    costs: CostSummary
    planned: PlannedRatio


def _exposure_hours(asset: Asset, window: TimeWindow) -> float:
    start = window.start
    if asset.install_date is not None:
        start = max(start, datetime.combine(asset.install_date, time.min))
    return max((window.end - start).total_seconds() / 3600.0, 0.0)


def _assets(session: Session, asset_id: int | None) -> list[Asset]:
    stmt = select(Asset).order_by(Asset.id)
    if asset_id is not None:
        stmt = stmt.where(Asset.id == asset_id)
    return list(session.scalars(stmt))


def reliability(
    session: Session, window: TimeWindow, asset_id: int | None = None
) -> ReliabilityKPIs:
    """MTBF, MTTR and availability for one asset, or the whole fleet when ``asset_id`` is None."""
    assets = _assets(session, asset_id)
    exposure = sum(_exposure_hours(asset, window) for asset in assets)

    stmt = select(FailureEvent).where(
        FailureEvent.occurred_at >= window.start, FailureEvent.occurred_at < window.end
    )
    if asset_id is not None:
        stmt = stmt.where(FailureEvent.asset_id == asset_id)
    events = list(session.scalars(stmt))

    repair_times = [
        hours for hours in (e.effective_downtime_hours for e in events) if hours is not None
    ]
    downtime = sum(repair_times)
    operating = max(exposure - downtime, 0.0)
    failures = len(events)

    mtbf = operating / failures if failures else None
    mttr = downtime / len(repair_times) if repair_times else None
    if failures == 0:
        availability = 1.0 if exposure > 0 else None
    elif mtbf is not None and mttr is not None and (mtbf + mttr) > 0:
        availability = mtbf / (mtbf + mttr)
    else:
        availability = None

    return ReliabilityKPIs(
        failures=failures,
        exposure_hours=exposure,
        downtime_hours=downtime,
        operating_hours=operating,
        mtbf_hours=mtbf,
        mttr_hours=mttr,
        availability=availability,
    )


def backlog(
    session: Session, as_of: datetime | None = None, asset_id: int | None = None
) -> BacklogSummary:
    """Active work orders created before ``as_of`` (default: now), counted by priority.

    ``overdue`` counts active work orders whose due date is before ``as_of``.
    """
    as_of = as_of or utcnow()
    stmt = select(WorkOrder).where(
        WorkOrder.status.in_(ACTIVE_STATUSES), WorkOrder.created_at < as_of
    )
    if asset_id is not None:
        stmt = stmt.where(WorkOrder.asset_id == asset_id)
    counts = dict.fromkeys(WorkOrderPriority, 0)
    overdue = 0
    for work_order in session.scalars(stmt):
        counts[WorkOrderPriority(work_order.priority)] += 1
        if work_order.due_date is not None and work_order.due_date < as_of:
            overdue += 1
    return BacklogSummary(by_priority=counts, overdue=overdue)


def maintenance_costs(
    session: Session, window: TimeWindow, asset_id: int | None = None
) -> CostSummary:
    """Labour and parts cost of work orders completed within the window."""
    stmt = select(WorkOrder).where(
        WorkOrder.status == WorkOrderStatus.COMPLETED,
        WorkOrder.completed_at >= window.start,
        WorkOrder.completed_at < window.end,
    )
    if asset_id is not None:
        stmt = stmt.where(WorkOrder.asset_id == asset_id)
    labour = parts = 0.0
    count = 0
    by_type = dict.fromkeys(WorkOrderType, 0.0)
    for work_order in session.scalars(stmt):
        count += 1
        labour += work_order.labour_cost or 0.0
        parts += work_order.parts_cost or 0.0
        by_type[WorkOrderType(work_order.type)] += work_order.total_cost
    return CostSummary(
        work_orders=count,
        labour_cost=round(labour, 2),
        parts_cost=round(parts, 2),
        by_type={k: round(v, 2) for k, v in by_type.items()},
    )


def planned_ratio(
    session: Session, window: TimeWindow, asset_id: int | None = None
) -> PlannedRatio:
    """Planned versus unplanned work orders created in the window (cancelled excluded)."""
    stmt = select(WorkOrder.type).where(
        WorkOrder.status != WorkOrderStatus.CANCELLED,
        WorkOrder.created_at >= window.start,
        WorkOrder.created_at < window.end,
    )
    if asset_id is not None:
        stmt = stmt.where(WorkOrder.asset_id == asset_id)
    types = list(session.scalars(stmt))
    planned = sum(1 for t in types if t in PLANNED_TYPES)
    return PlannedRatio(planned=planned, unplanned=len(types) - planned)


def kpi_report(
    session: Session, window: TimeWindow, asset_id: int | None = None
) -> MaintenanceKPIs:
    """All KPIs for one asset, or the whole fleet when ``asset_id`` is None.

    The backlog is evaluated as of ``window.end``.
    """
    return MaintenanceKPIs(
        window=window,
        reliability=reliability(session, window, asset_id),
        backlog=backlog(session, window.end, asset_id),
        costs=maintenance_costs(session, window, asset_id),
        planned=planned_ratio(session, window, asset_id),
    )


def kpis_by_asset(session: Session, window: TimeWindow) -> dict[str, MaintenanceKPIs]:
    """KPI report for every asset, keyed by asset code."""
    return {asset.code: kpi_report(session, window, asset.id) for asset in _assets(session, None)}
