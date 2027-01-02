"""Liveness and model metadata."""

from __future__ import annotations

from fastapi import APIRouter

from smart_maintenance import __version__
from smart_maintenance.api.deps import PlatformDep
from smart_maintenance.api.schemas import Health, ModelInfo

router = APIRouter()


@router.get("/health", response_model=Health, tags=["system"], summary="Service health")
def health(platform: PlatformDep) -> Health:
    """Liveness probe that also reports the served model version."""
    return Health(
        version=__version__,
        subset=platform.bundle.subset,
        model_version=platform.bundle.version,
        engines=int(platform.fleet_history["unit"].nunique()),
    )


@router.get("/api/v1/model", response_model=ModelInfo, tags=["system"], summary="Served model")
def model_info(platform: PlatformDep) -> dict:
    """Metrics of the served model bundle and the registry history of its subset."""
    return platform.model_info()
