"""CMMS work orders: listing, creation, lifecycle transitions and AI synchronisation."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Query, status

from smart_maintenance.api.deps import PlatformDep
from smart_maintenance.api.schemas import (
    AssignRequest,
    CancelRequest,
    CompleteRequest,
    Priority,
    SyncResponse,
    TechnicianOut,
    WorkOrderCreate,
    WorkOrderOut,
    WorkOrderStatusName,
)

router = APIRouter(prefix="/api/v1", tags=["work orders"])


@router.get("/work-orders", response_model=list[WorkOrderOut], summary="List work orders")
def list_work_orders(
    platform: PlatformDep,
    status_: Annotated[list[WorkOrderStatusName] | None, Query(alias="status")] = None,
    priority: Priority | None = None,
    asset_code: str | None = None,
    active_only: bool = False,
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
) -> list[dict]:
    """Work orders, newest first."""
    rows = platform.list_work_orders(
        status=status_, priority=priority, asset_code=asset_code, active_only=active_only
    )
    return rows[:limit]


@router.post(
    "/work-orders",
    response_model=WorkOrderOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create a work order",
)
def create_work_order(body: WorkOrderCreate, platform: PlatformDep) -> dict:
    """Create a manual work order against an asset."""
    return platform.create_work_order(
        body.asset_code,
        body.title,
        description=body.description,
        wo_type=body.type,
        priority=body.priority,
        required_skill=body.required_skill,
        estimated_hours=body.estimated_hours,
        due_date=body.due_date,
    )


@router.post(
    "/work-orders/sync",
    response_model=SyncResponse,
    summary="Create work orders from predictions",
)
def sync_work_orders(platform: PlatformDep) -> dict:
    """Turn the current fleet predictions into predictive work orders (idempotent)."""
    return platform.sync_work_orders()


@router.get("/work-orders/{number}", response_model=WorkOrderOut, summary="Get a work order")
def get_work_order(number: str, platform: PlatformDep) -> dict:
    return platform.get_work_order(number)


@router.post("/work-orders/{number}/assign", response_model=WorkOrderOut, summary="Assign")
def assign(number: str, body: AssignRequest, platform: PlatformDep) -> dict:
    """Assign a qualified, active technician (409 if the state or skills do not allow it)."""
    return platform.assign_work_order(number, body.technician_id)


@router.post("/work-orders/{number}/start", response_model=WorkOrderOut, summary="Start work")
def start(number: str, platform: PlatformDep) -> dict:
    return platform.start_work_order(number)


@router.post("/work-orders/{number}/complete", response_model=WorkOrderOut, summary="Complete")
def complete(number: str, body: CompleteRequest, platform: PlatformDep) -> dict:
    """Close an in-progress order, booking labour and issuing its spare parts."""
    return platform.complete_work_order(number, body.actual_hours, notes=body.notes)


@router.post("/work-orders/{number}/cancel", response_model=WorkOrderOut, summary="Cancel")
def cancel(
    number: str,
    platform: PlatformDep,
    body: Annotated[CancelRequest | None, Body()] = None,
) -> dict:
    """Cancel a non-terminal order and release its part reservations."""
    return platform.cancel_work_order(number, reason=body.reason if body else None)


@router.get("/technicians", response_model=list[TechnicianOut], summary="List technicians")
def technicians(platform: PlatformDep, active_only: bool = True) -> list[dict]:
    return platform.list_technicians(active_only=active_only)
