"""Fleet health, engine detail, ad-hoc prediction and maintenance economics."""

from __future__ import annotations

import math
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Query

from smart_maintenance.api.deps import PlatformDep
from smart_maintenance.api.schemas import (
    AssetDetail,
    EconomicsResponse,
    FleetResponse,
    PredictRequest,
    PredictResponse,
    RiskLevel,
)

router = APIRouter(prefix="/api/v1", tags=["fleet"])


def _clean(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):  # numpy scalar
        return value.item()
    return value


def prediction_record(row: dict[str, Any]) -> dict[str, Any]:
    """A fleet or prediction row with factors as ``{factor, contribution}`` objects."""
    record = {k: _clean(v) for k, v in row.items() if k != "top_factors"}
    record["top_factors"] = [
        {"factor": str(name), "contribution": float(value)}
        for name, value in (row.get("top_factors") or [])
    ]
    return record


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [prediction_record(row) for row in frame.to_dict(orient="records")]


@router.get("/fleet", response_model=FleetResponse, summary="Fleet health")
def fleet(
    platform: PlatformDep,
    risk: Annotated[list[RiskLevel] | None, Query(description="Keep only these risks")] = None,
    limit: Annotated[int | None, Query(ge=1, le=10_000)] = None,
) -> dict:
    """Latest RUL interval, risk and failure mode of every engine, most urgent first."""
    frame = platform.fleet_predictions()
    if risk:
        frame = frame[frame["risk"].isin(risk)]
    if limit is not None:
        frame = frame.head(limit)
    return {"summary": platform.fleet_summary(), "items": records(frame)}


@router.get("/assets/{code}", response_model=AssetDetail, summary="Engine detail")
def asset_detail(
    code: str,
    platform: PlatformDep,
    include_history: Annotated[bool, Query(description="Return sensor history")] = True,
) -> dict:
    """Prediction, top factors, open work orders and (optionally) sensor history."""
    detail = platform.asset_detail(code)
    prediction = prediction_record(
        {
            **detail["prediction"],
            "top_factors": [(f["factor"], f["contribution"]) for f in detail["top_factors"]],
        }
    )
    history = None
    if include_history:
        cols = ["cycle", *detail["sensors"]]
        frame = detail["history"][cols]
        history = {c: [float(v) for v in frame[c]] for c in cols}
    return {
        "asset": detail["asset"],
        "prediction": prediction,
        "sensors": detail["sensors"],
        "sensor_descriptions": detail["sensor_descriptions"],
        "history": history,
        "open_work_orders": detail["open_work_orders"],
    }


@router.get(
    "/assets/{code}/economics",
    response_model=EconomicsResponse,
    summary="Optimal maintenance time and savings",
)
def economics(code: str, platform: PlatformDep) -> dict:
    """Cost-optimal intervention time for the engine and savings versus run-to-failure."""
    return platform.maintenance_economics(code)


@router.post("/predict", response_model=PredictResponse, summary="Score raw sensor history")
def predict(body: PredictRequest, platform: PlatformDep) -> dict:
    """Score raw C-MAPSS sensor rows: one RUL interval, risk and failure mode per unit."""
    frame = pd.DataFrame([row.model_dump() for row in body.rows])
    scored = platform.predict_history(frame, n_factors=body.n_factors)
    return {"model_version": platform.bundle.version, "predictions": records(scored)}
