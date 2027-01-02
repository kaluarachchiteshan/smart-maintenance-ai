"""Maintenance schedule, KPIs and model drift."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import APIRouter, Query

from smart_maintenance.api.deps import PlatformDep
from smart_maintenance.api.schemas import DriftResponse, KPIResponse, ScheduleResponse

router = APIRouter(prefix="/api/v1")


def _rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    for row in frame.to_dict(orient="records"):
        clean = {}
        for key, value in row.items():
            if hasattr(value, "to_pydatetime"):
                value = value.to_pydatetime()
            elif hasattr(value, "item"):
                value = value.item()
            if isinstance(value, float) and math.isnan(value):
                value = None
            clean[key] = value
        out.append(clean)
    return out


@router.get(
    "/schedule", response_model=ScheduleResponse, tags=["planning"], summary="Maintenance plan"
)
def schedule(
    platform: PlatformDep,
    horizon_days: Annotated[int, Query(ge=1, le=90)] = 14,
    time_limit_s: Annotated[float, Query(gt=0, le=120)] = 10.0,
    method: Literal["auto", "cpsat", "greedy"] = "auto",
) -> dict:
    """Optimise technician assignments for the open predictive and corrective work."""
    result = platform.build_schedule(horizon_days, time_limit_s, method=method)
    sched = result.schedule
    return {
        "start": result.start,
        "horizon_days": horizon_days,
        "solver": sched.solver,
        "status": sched.status.value,
        "objective": sched.objective,
        "total_weighted_lateness": sched.total_weighted_lateness,
        "wall_time_s": sched.wall_time_s,
        "summary": result.summary,
        "assignments": _rows(result.frame),
        "unscheduled": _rows(result.unscheduled),
        "utilisation": _rows(result.utilisation),
    }


@router.get("/kpis", response_model=KPIResponse, tags=["planning"], summary="Maintenance KPIs")
def kpis(platform: PlatformDep, window_days: Annotated[int, Query(ge=1, le=3650)] = 365) -> dict:
    """MTBF, MTTR, availability, backlog, costs and planned ratio over a trailing window."""
    return platform.kpis(window_days)


@router.get("/drift", response_model=DriftResponse, tags=["model"], summary="Input drift")
def drift(platform: PlatformDep) -> dict:
    """PSI and KS drift of the live fleet's sensors against the training reference."""
    report = platform.drift_report()
    if report is None:
        return {
            "available": False,
            "status": "unknown",
            "summary": "The served model has no drift reference.",
            "drifted": [],
            "features": [],
        }
    features = report.features.reset_index()
    return {
        "available": True,
        "status": report.status,
        "summary": report.summary(),
        "drifted": list(report.drifted),
        "features": _rows(features),
    }
