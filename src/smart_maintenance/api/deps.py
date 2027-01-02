"""Dependency injection of the :class:`MaintenancePlatform` into route handlers."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from smart_maintenance.platform import MaintenancePlatform


def get_platform(request: Request) -> MaintenancePlatform:
    """The platform stored on the application state at startup."""
    platform = getattr(request.app.state, "platform", None)
    if platform is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Platform is not ready")
    return platform


PlatformDep = Annotated[MaintenancePlatform, Depends(get_platform)]
