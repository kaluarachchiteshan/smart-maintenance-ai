"""Spare-part inventory: reservations against work orders, consumption and replenishment."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from smart_maintenance.cmms.models import SparePart, WorkOrder, WorkOrderPart

__all__ = [
    "InsufficientStockError",
    "InventoryError",
    "ReorderSuggestion",
    "add_unreserved_line",
    "consume_line",
    "consume_part",
    "get_part_by_sku",
    "low_stock_parts",
    "release_line",
    "reorder_suggestions",
    "reserve_part",
    "restock",
]


class InventoryError(Exception):
    """Base class for inventory errors."""


class InsufficientStockError(InventoryError):
    """Raised when a reservation or issue exceeds the stock that can be used."""

    def __init__(self, part: SparePart, requested: int, available: int) -> None:
        self.sku = part.sku
        self.requested = requested
        self.available = available
        super().__init__(
            f"Insufficient stock for {part.sku}: requested {requested}, available {available}"
        )


@dataclass(frozen=True, slots=True)
class ReorderSuggestion:
    """Proposed purchase to bring a part back to a healthy stock level."""

    sku: str
    name: str
    quantity_available: int
    reorder_level: int
    order_quantity: int
    lead_time_days: int
    estimated_cost: float


def _require_positive(quantity: int) -> None:
    if quantity <= 0:
        raise ValueError(f"quantity must be positive, got {quantity}")


def _find_line(work_order: WorkOrder, part: SparePart) -> WorkOrderPart | None:
    return next((ln for ln in work_order.parts if ln.part is part), None)


def get_part_by_sku(session: Session, sku: str) -> SparePart | None:
    """Look up a spare part by SKU."""
    return session.scalar(select(SparePart).where(SparePart.sku == sku))


def reserve_part(
    session: Session, work_order: WorkOrder, part: SparePart, quantity: int
) -> WorkOrderPart:
    """Reserve ``quantity`` units of ``part`` for ``work_order``.

    If the work order already has a line for the part, the line grows. A line that
    was added unreserved (awaiting stock) becomes reserved for its full quantity.

    Raises:
        InsufficientStockError: if the free stock cannot cover the reservation.
        ValueError: if ``quantity`` is not positive.
    """
    _require_positive(quantity)
    line = _find_line(work_order, part)
    if line is not None and line.consumed:
        raise InventoryError(f"Part {part.sku} was already consumed on {work_order.number}")

    to_reserve = quantity if line is None or line.reserved else line.quantity + quantity
    if part.quantity_available < to_reserve:
        raise InsufficientStockError(part, to_reserve, part.quantity_available)

    part.quantity_reserved += to_reserve
    if line is None:
        line = WorkOrderPart(part=part, quantity=quantity, reserved=True)
        work_order.parts.append(line)
    else:
        line.quantity += quantity
        line.reserved = True
    session.flush()
    return line


def add_unreserved_line(work_order: WorkOrder, part: SparePart, quantity: int) -> WorkOrderPart:
    """Attach a part requirement without reserving stock (e.g. awaiting replenishment)."""
    _require_positive(quantity)
    line = _find_line(work_order, part)
    if line is None:
        line = WorkOrderPart(part=part, quantity=quantity, reserved=False)
        work_order.parts.append(line)
    elif line.reserved or line.consumed:
        raise InventoryError(f"Part {part.sku} already has a reserved or consumed line")
    else:
        line.quantity += quantity
    return line


def release_line(line: WorkOrderPart) -> None:
    """Return the reservation held by ``line`` to free stock."""
    if line.reserved and not line.consumed:
        line.part.quantity_reserved -= line.quantity
        line.reserved = False


def consume_line(line: WorkOrderPart) -> float:
    """Issue the parts of ``line`` from stock and return their cost.

    Reserved lines draw down their reservation; unreserved lines draw from free stock.

    Raises:
        InsufficientStockError: if an unreserved line exceeds the free stock.
    """
    if line.consumed:
        return 0.0
    part = line.part
    if line.reserved:
        part.quantity_reserved -= line.quantity
    elif part.quantity_available < line.quantity:
        raise InsufficientStockError(part, line.quantity, part.quantity_available)
    part.quantity_on_hand -= line.quantity
    line.reserved = False
    line.consumed = True
    return line.quantity * part.unit_cost


def consume_part(session: Session, part: SparePart, quantity: int) -> float:
    """Issue free stock directly (not via a work order) and return its cost."""
    _require_positive(quantity)
    if part.quantity_available < quantity:
        raise InsufficientStockError(part, quantity, part.quantity_available)
    part.quantity_on_hand -= quantity
    session.flush()
    return quantity * part.unit_cost


def restock(session: Session, part: SparePart, quantity: int) -> SparePart:
    """Receive ``quantity`` units of ``part`` into stock."""
    _require_positive(quantity)
    part.quantity_on_hand += quantity
    session.flush()
    return part


def low_stock_parts(session: Session) -> list[SparePart]:
    """Parts whose free stock is at or below their reorder level, ordered by SKU."""
    available = SparePart.quantity_on_hand - SparePart.quantity_reserved
    stmt = select(SparePart).where(available <= SparePart.reorder_level).order_by(SparePart.sku)
    return list(session.scalars(stmt))


def reorder_suggestions(session: Session) -> list[ReorderSuggestion]:
    """Suggest purchase quantities that lift each low-stock part to twice its reorder level.

    Parts with a reorder level of zero still get at least one unit when they are out of stock.
    """
    suggestions: list[ReorderSuggestion] = []
    for part in low_stock_parts(session):
        target = part.reorder_level * 2
        quantity = max(target - part.quantity_available, 1 if part.quantity_available <= 0 else 0)
        if quantity <= 0:
            continue
        suggestions.append(
            ReorderSuggestion(
                sku=part.sku,
                name=part.name,
                quantity_available=part.quantity_available,
                reorder_level=part.reorder_level,
                order_quantity=quantity,
                lead_time_days=part.lead_time_days,
                estimated_cost=round(quantity * part.unit_cost, 2),
            )
        )
    return suggestions
