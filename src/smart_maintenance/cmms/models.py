"""Typed ORM entities of the CMMS.

The asset hierarchy follows ISA-95 levels: ``Site -> Area -> ProductionLine -> Asset``.
Each turbofan engine asset carries the C-MAPSS ``unit_id`` so that model predictions
can be linked to the physical asset they describe.
"""

from __future__ import annotations

import enum
from datetime import date, datetime

from sqlalchemy import (
    JSON,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy import Enum as SAEnum
from sqlalchemy.orm import Mapped, mapped_column, relationship

from smart_maintenance.cmms.db import Base, utcnow

__all__ = [
    "ACTIVE_STATUSES",
    "PLANNED_TYPES",
    "PRIORITY_RANK",
    "Area",
    "Asset",
    "AssetStatus",
    "FailureEvent",
    "ProductionLine",
    "Shift",
    "Site",
    "SparePart",
    "Technician",
    "WorkOrder",
    "WorkOrderPart",
    "WorkOrderPriority",
    "WorkOrderSource",
    "WorkOrderStatus",
    "WorkOrderType",
]


class AssetStatus(enum.StrEnum):
    """Operational condition of an asset."""

    OPERATIONAL = "operational"
    DEGRADED = "degraded"
    DOWN = "down"


class Shift(enum.StrEnum):
    """Working shift of a technician."""

    DAY = "day"
    NIGHT = "night"


class WorkOrderType(enum.StrEnum):
    """Maintenance strategy behind a work order."""

    PREDICTIVE = "predictive"
    PREVENTIVE = "preventive"
    CORRECTIVE = "corrective"


class WorkOrderPriority(enum.StrEnum):
    """Urgency of a work order."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class WorkOrderStatus(enum.StrEnum):
    """Lifecycle state of a work order."""

    OPEN = "open"
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class WorkOrderSource(enum.StrEnum):
    """Origin of a work order."""

    AI = "ai"
    MANUAL = "manual"


#: Higher number means more urgent.
PRIORITY_RANK: dict[WorkOrderPriority, int] = {
    WorkOrderPriority.LOW: 0,
    WorkOrderPriority.MEDIUM: 1,
    WorkOrderPriority.HIGH: 2,
    WorkOrderPriority.CRITICAL: 3,
}

#: Statuses of work orders that still require effort (the maintenance backlog).
ACTIVE_STATUSES: frozenset[WorkOrderStatus] = frozenset(
    {WorkOrderStatus.OPEN, WorkOrderStatus.ASSIGNED, WorkOrderStatus.IN_PROGRESS}
)

#: Work-order types counted as planned maintenance.
PLANNED_TYPES: frozenset[WorkOrderType] = frozenset(
    {WorkOrderType.PREDICTIVE, WorkOrderType.PREVENTIVE}
)


def _enum(enum_cls: type[enum.Enum]) -> SAEnum:
    """Store an enum by its value as a portable VARCHAR column."""
    return SAEnum(
        enum_cls,
        native_enum=False,
        length=20,
        validate_strings=True,
        values_callable=lambda members: [member.value for member in members],
    )


class Site(Base):
    """ISA-95 site: a physical plant."""

    __tablename__ = "cmms_sites"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    location: Mapped[str | None] = mapped_column(String(120))

    areas: Mapped[list[Area]] = relationship(
        back_populates="site", cascade="all, delete-orphan", order_by="Area.id"
    )

    def __repr__(self) -> str:
        return f"Site(id={self.id!r}, name={self.name!r})"


class Area(Base):
    """ISA-95 area within a site."""

    __tablename__ = "cmms_areas"
    __table_args__ = (UniqueConstraint("site_id", "name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    site_id: Mapped[int] = mapped_column(ForeignKey("cmms_sites.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(120))

    site: Mapped[Site] = relationship(back_populates="areas")
    lines: Mapped[list[ProductionLine]] = relationship(
        back_populates="area", cascade="all, delete-orphan", order_by="ProductionLine.id"
    )

    def __repr__(self) -> str:
        return f"Area(id={self.id!r}, name={self.name!r})"


class ProductionLine(Base):
    """ISA-95 production line (work centre) within an area."""

    __tablename__ = "cmms_production_lines"
    __table_args__ = (UniqueConstraint("area_id", "name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    area_id: Mapped[int] = mapped_column(ForeignKey("cmms_areas.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(120))

    area: Mapped[Area] = relationship(back_populates="lines")
    assets: Mapped[list[Asset]] = relationship(back_populates="line", order_by="Asset.id")

    def __repr__(self) -> str:
        return f"ProductionLine(id={self.id!r}, name={self.name!r})"


class Asset(Base):
    """Maintainable equipment, e.g. a turbofan engine identified by its C-MAPSS unit number."""

    __tablename__ = "cmms_assets"
    __table_args__ = (CheckConstraint("criticality BETWEEN 1 AND 5", name="ck_asset_criticality"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    line_id: Mapped[int] = mapped_column(ForeignKey("cmms_production_lines.id"))
    code: Mapped[str] = mapped_column(String(40), unique=True)
    name: Mapped[str] = mapped_column(String(120))
    asset_type: Mapped[str] = mapped_column(String(60), default="turbofan_engine")
    unit_id: Mapped[int | None] = mapped_column(Integer, unique=True)
    criticality: Mapped[int] = mapped_column(Integer, default=3)
    install_date: Mapped[date | None] = mapped_column(Date)
    status: Mapped[AssetStatus] = mapped_column(_enum(AssetStatus), default=AssetStatus.OPERATIONAL)

    line: Mapped[ProductionLine] = relationship(back_populates="assets")
    work_orders: Mapped[list[WorkOrder]] = relationship(
        back_populates="asset", order_by="WorkOrder.id"
    )
    failure_events: Mapped[list[FailureEvent]] = relationship(
        back_populates="asset", order_by="FailureEvent.occurred_at"
    )

    def __repr__(self) -> str:
        return f"Asset(id={self.id!r}, code={self.code!r}, unit_id={self.unit_id!r})"


class Technician(Base):
    """Maintenance technician with a set of skills and a labour rate."""

    __tablename__ = "cmms_technicians"
    __table_args__ = (CheckConstraint("hourly_rate >= 0", name="ck_technician_rate"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    skills: Mapped[list[str]] = mapped_column(JSON, default=list)
    shift: Mapped[Shift] = mapped_column(_enum(Shift), default=Shift.DAY)
    hourly_rate: Mapped[float] = mapped_column(Float, default=0.0)
    active: Mapped[bool] = mapped_column(default=True)

    work_orders: Mapped[list[WorkOrder]] = relationship(back_populates="technician")

    def has_skill(self, skill: str) -> bool:
        """Return whether the technician holds ``skill`` (case-insensitive)."""
        wanted = skill.strip().lower()
        return any(s.strip().lower() == wanted for s in self.skills or [])

    def __repr__(self) -> str:
        return f"Technician(id={self.id!r}, name={self.name!r})"


class SparePart(Base):
    """Stocked spare part.

    ``quantity_reserved`` is the part of ``quantity_on_hand`` already promised to
    work orders; only :attr:`quantity_available` can be reserved again.
    """

    __tablename__ = "cmms_spare_parts"
    __table_args__ = (
        CheckConstraint("quantity_on_hand >= 0", name="ck_part_on_hand"),
        CheckConstraint("quantity_reserved >= 0", name="ck_part_reserved"),
        CheckConstraint("quantity_reserved <= quantity_on_hand", name="ck_part_reserved_le"),
        CheckConstraint("reorder_level >= 0", name="ck_part_reorder_level"),
        CheckConstraint("unit_cost >= 0", name="ck_part_unit_cost"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    sku: Mapped[str] = mapped_column(String(40), unique=True)
    name: Mapped[str] = mapped_column(String(120))
    quantity_on_hand: Mapped[int] = mapped_column(Integer, default=0)
    quantity_reserved: Mapped[int] = mapped_column(Integer, default=0)
    reorder_level: Mapped[int] = mapped_column(Integer, default=0)
    lead_time_days: Mapped[int] = mapped_column(Integer, default=0)
    unit_cost: Mapped[float] = mapped_column(Float, default=0.0)

    @property
    def quantity_available(self) -> int:
        """Stock that is on hand and not reserved."""
        return (self.quantity_on_hand or 0) - (self.quantity_reserved or 0)

    def __repr__(self) -> str:
        return f"SparePart(id={self.id!r}, sku={self.sku!r}, on_hand={self.quantity_on_hand!r})"


class WorkOrder(Base):
    """A unit of maintenance work against an asset."""

    __tablename__ = "cmms_work_orders"
    __table_args__ = (
        CheckConstraint("estimated_hours IS NULL OR estimated_hours >= 0", name="ck_wo_est"),
        CheckConstraint("actual_hours IS NULL OR actual_hours >= 0", name="ck_wo_actual"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    number: Mapped[str] = mapped_column(String(20), unique=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("cmms_assets.id"), index=True)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    type: Mapped[WorkOrderType] = mapped_column(_enum(WorkOrderType))
    priority: Mapped[WorkOrderPriority] = mapped_column(
        _enum(WorkOrderPriority), default=WorkOrderPriority.MEDIUM
    )
    status: Mapped[WorkOrderStatus] = mapped_column(
        _enum(WorkOrderStatus), default=WorkOrderStatus.OPEN, index=True
    )
    source: Mapped[WorkOrderSource] = mapped_column(
        _enum(WorkOrderSource), default=WorkOrderSource.MANUAL
    )
    required_skill: Mapped[str | None] = mapped_column(String(60))
    predicted_rul: Mapped[float | None] = mapped_column(Float)
    rul_lower: Mapped[float | None] = mapped_column(Float)
    rul_upper: Mapped[float | None] = mapped_column(Float)
    failure_mode: Mapped[str | None] = mapped_column(String(60))
    due_date: Mapped[datetime | None] = mapped_column(DateTime)
    technician_id: Mapped[int | None] = mapped_column(ForeignKey("cmms_technicians.id"))
    estimated_hours: Mapped[float | None] = mapped_column(Float)
    actual_hours: Mapped[float | None] = mapped_column(Float)
    labour_cost: Mapped[float] = mapped_column(Float, default=0.0)
    parts_cost: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime)
    notes: Mapped[str | None] = mapped_column(Text)

    asset: Mapped[Asset] = relationship(back_populates="work_orders")
    technician: Mapped[Technician | None] = relationship(back_populates="work_orders")
    parts: Mapped[list[WorkOrderPart]] = relationship(
        back_populates="work_order", cascade="all, delete-orphan", order_by="WorkOrderPart.id"
    )

    @property
    def is_active(self) -> bool:
        """Whether the work order is still part of the backlog."""
        return self.status in ACTIVE_STATUSES

    @property
    def total_cost(self) -> float:
        """Labour plus parts cost."""
        return (self.labour_cost or 0.0) + (self.parts_cost or 0.0)

    def add_note(self, text: str) -> None:
        """Append a line to the free-text notes."""
        self.notes = f"{self.notes}\n{text}" if self.notes else text

    def __repr__(self) -> str:
        return f"WorkOrder(number={self.number!r}, status={self.status!s})"


class WorkOrderPart(Base):
    """Spare part line on a work order."""

    __tablename__ = "cmms_work_order_parts"
    __table_args__ = (
        UniqueConstraint("work_order_id", "part_id"),
        CheckConstraint("quantity > 0", name="ck_wop_quantity"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    work_order_id: Mapped[int] = mapped_column(
        ForeignKey("cmms_work_orders.id", ondelete="CASCADE")
    )
    part_id: Mapped[int] = mapped_column(ForeignKey("cmms_spare_parts.id"))
    quantity: Mapped[int] = mapped_column(Integer)
    reserved: Mapped[bool] = mapped_column(default=False)
    consumed: Mapped[bool] = mapped_column(default=False)

    work_order: Mapped[WorkOrder] = relationship(back_populates="parts")
    part: Mapped[SparePart] = relationship()

    def __repr__(self) -> str:
        return f"WorkOrderPart(part_id={self.part_id!r}, quantity={self.quantity!r})"


class FailureEvent(Base):
    """A functional failure of an asset; feeds MTBF/MTTR and the model feedback loop."""

    __tablename__ = "cmms_failure_events"
    __table_args__ = (
        CheckConstraint("downtime_hours IS NULL OR downtime_hours >= 0", name="ck_fe_downtime"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("cmms_assets.id"), index=True)
    work_order_id: Mapped[int | None] = mapped_column(ForeignKey("cmms_work_orders.id"))
    occurred_at: Mapped[datetime] = mapped_column(DateTime)
    repaired_at: Mapped[datetime | None] = mapped_column(DateTime)
    failure_mode: Mapped[str | None] = mapped_column(String(60))
    downtime_hours: Mapped[float | None] = mapped_column(Float)
    notes: Mapped[str | None] = mapped_column(Text)

    asset: Mapped[Asset] = relationship(back_populates="failure_events")
    work_order: Mapped[WorkOrder | None] = relationship()

    @property
    def effective_downtime_hours(self) -> float | None:
        """Recorded downtime, or the span between failure and repair when not recorded."""
        if self.downtime_hours is not None:
            return self.downtime_hours
        if self.repaired_at is not None:
            return max((self.repaired_at - self.occurred_at).total_seconds() / 3600.0, 0.0)
        return None

    def __repr__(self) -> str:
        return f"FailureEvent(asset_id={self.asset_id!r}, occurred_at={self.occurred_at!r})"
