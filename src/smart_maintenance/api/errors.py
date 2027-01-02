"""Mapping of service-layer exceptions to HTTP responses."""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from smart_maintenance.api.middleware import request_id_of
from smart_maintenance.cmms.inventory import InventoryError
from smart_maintenance.cmms.workorders import WorkOrderError
from smart_maintenance.platform import NotFoundError


def _error(request: Request, code: int, detail: str) -> JSONResponse:
    return JSONResponse(
        status_code=code, content={"detail": detail, "request_id": request_id_of(request)}
    )


async def _not_found(request: Request, exc: Exception) -> JSONResponse:
    return _error(request, status.HTTP_404_NOT_FOUND, str(exc))


async def _conflict(request: Request, exc: Exception) -> JSONResponse:
    return _error(request, status.HTTP_409_CONFLICT, str(exc))


async def _unprocessable(request: Request, exc: Exception) -> JSONResponse:
    return _error(request, 422, str(exc))


def install_error_handlers(app: FastAPI) -> None:
    """404 for unknown resources, 409 for illegal state changes, 422 for bad values."""
    app.add_exception_handler(NotFoundError, _not_found)
    app.add_exception_handler(WorkOrderError, _conflict)  # invalid transition, assignment
    app.add_exception_handler(InventoryError, _conflict)  # insufficient stock
    app.add_exception_handler(ValueError, _unprocessable)
