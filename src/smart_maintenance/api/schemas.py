"""Pydantic v2 request and response models of the REST API."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from smart_maintenance.data.loader import SENSOR_COLUMNS, SETTING_COLUMNS

RiskLevel = Literal["critical", "high", "medium", "low"]
Priority = Literal["critical", "high", "medium", "low"]
WorkOrderTypeName = Literal["predictive", "preventive", "corrective"]
WorkOrderStatusName = Literal["open", "assigned", "in_progress", "completed", "cancelled"]


class ErrorResponse(BaseModel):
    detail: str
    request_id: str | None = None


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    subset: str
    model_version: str
    engines: int


class Factor(BaseModel):
    factor: str = Field(description="Sensor in engineering language")
    contribution: float = Field(description="Cycles of RUL added (+) or removed (-)")


class RulPrediction(BaseModel):
    unit: int
    cycle: int
    rul_mean: float = Field(description="Point estimate of the remaining useful life (cycles)")
    rul_lower: float = Field(description="Lower bound of the conformal interval")
    rul_upper: float = Field(description="Upper bound of the conformal interval")
    risk: RiskLevel
    failure_mode: str | None = None
    top_factors: list[Factor] = Field(default_factory=list)


class FleetItem(RulPrediction):
    asset_code: str
    asset_name: str


class FleetSummary(BaseModel):
    engines: int
    risk_counts: dict[str, int]
    mean_rul: float | None
    min_rul_lower: float | None
    open_work_orders: int
    model_version: str


class FleetResponse(BaseModel):
    summary: FleetSummary
    items: list[FleetItem]


class AssetInfo(BaseModel):
    code: str
    name: str | None = None
    unit_id: int | None = None
    asset_type: str | None = None
    criticality: int | None = None
    status: str | None = None
    install_date: date | None = None
    line: str | None = None
    area: str | None = None


class WorkOrderPart(BaseModel):
    sku: str
    name: str
    quantity: int
    reserved: bool
    consumed: bool


class WorkOrderOut(BaseModel):
    number: str
    asset_code: str
    title: str
    description: str = ""
    type: WorkOrderTypeName
    priority: Priority
    status: WorkOrderStatusName
    source: str
    required_skill: str | None = None
    predicted_rul: float | None = None
    rul_lower: float | None = None
    rul_upper: float | None = None
    failure_mode: str | None = None
    due_date: datetime | None = None
    technician_id: int | None = None
    technician: str | None = None
    estimated_hours: float | None = None
    actual_hours: float | None = None
    labour_cost: float = 0.0
    parts_cost: float = 0.0
    total_cost: float = 0.0
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    notes: str | None = None
    parts: list[WorkOrderPart] = Field(default_factory=list)


class AssetDetail(BaseModel):
    asset: AssetInfo
    prediction: FleetItem
    sensors: list[str] = Field(description="Informative sensors used by the model")
    sensor_descriptions: dict[str, str]
    history: dict[str, list[float]] | None = Field(
        default=None, description="Column-oriented sensor history: cycle plus each sensor"
    )
    open_work_orders: list[WorkOrderOut]


_SENSOR_FIELDS: dict[str, Any] = {name: (float, ...) for name in SETTING_COLUMNS + SENSOR_COLUMNS}

SensorRow = create_model(
    "SensorRow",
    __config__=ConfigDict(extra="ignore"),
    unit=(int, Field(ge=1, description="Engine unit number")),
    cycle=(int, Field(ge=1, description="Operating cycle")),
    **_SENSOR_FIELDS,
)
SensorRow.__doc__ = "One operating cycle in raw C-MAPSS columns (settings and 21 sensors)."


class PredictRequest(BaseModel):
    rows: list[SensorRow] = Field(  # type: ignore[valid-type]
        min_length=1,
        max_length=100_000,
        description="Raw sensor history; every unit is scored at its latest cycle",
    )
    n_factors: int = Field(default=3, ge=0, le=10)


class PredictResponse(BaseModel):
    model_version: str
    predictions: list[RulPrediction]


class WorkOrderCreate(BaseModel):
    asset_code: str = Field(examples=["ENG-001"])
    title: str = Field(min_length=1, max_length=200)
    description: str = ""
    type: WorkOrderTypeName = "corrective"
    priority: Priority = "medium"
    required_skill: str | None = Field(default=None, examples=["borescope"])
    estimated_hours: float | None = Field(default=None, ge=0)
    due_date: datetime | None = None


class AssignRequest(BaseModel):
    technician_id: int


class CompleteRequest(BaseModel):
    actual_hours: float = Field(ge=0)
    notes: str | None = None


class CancelRequest(BaseModel):
    reason: str | None = None


class SyncResponse(BaseModel):
    created: int
    escalated: int
    skipped: int
    created_numbers: list[str]
    escalated_numbers: list[str]
    skipped_reasons: dict[str, int]


class TechnicianOut(BaseModel):
    id: int
    name: str
    skills: list[str]
    shift: str
    hourly_rate: float
    active: bool


class ScheduledJob(BaseModel):
    job_id: str
    work_order: str
    asset_id: str
    technician_id: str
    day: int
    start_hour: float
    end_hour: float
    duration_hours: float
    start: datetime
    finish: datetime
    title: str
    priority: Priority
    type: str
    required_skill: str
    due_day: int | None = None
    days_late: int
    risk: float


class UnscheduledOut(BaseModel):
    job_id: str
    work_order: str
    asset_code: str
    priority: Priority
    reason: str
    detail: str


class Utilisation(BaseModel):
    technician_id: str
    utilisation: float
    jobs: int


class ScheduleResponse(BaseModel):
    start: datetime
    horizon_days: int
    solver: str
    status: str
    objective: float
    total_weighted_lateness: float
    wall_time_s: float
    summary: str
    assignments: list[ScheduledJob]
    unscheduled: list[UnscheduledOut]
    utilisation: list[Utilisation]


class KPIWindow(BaseModel):
    start: datetime
    end: datetime
    days: int


class Reliability(BaseModel):
    failures: int
    exposure_hours: float
    downtime_hours: float
    operating_hours: float
    mtbf_hours: float | None
    mttr_hours: float | None
    availability: float | None


class Backlog(BaseModel):
    total: int
    overdue: int
    by_priority: dict[str, int]


class Costs(BaseModel):
    work_orders: int
    labour_cost: float
    parts_cost: float
    total_cost: float
    by_type: dict[str, float]


class Planned(BaseModel):
    planned: int
    unplanned: int
    ratio: float | None


class KPIResponse(BaseModel):
    window: KPIWindow
    reliability: Reliability
    backlog: Backlog
    costs: Costs
    planned: Planned


class DriftFeature(BaseModel):
    feature: str
    psi: float
    ks: float
    status: Literal["ok", "warn", "alert"]


class DriftResponse(BaseModel):
    available: bool
    status: str
    summary: str
    drifted: list[str]
    features: list[DriftFeature]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class CopilotRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=40)


class CopilotResponse(BaseModel):
    answer: str
    sources: list[str]
    assets: list[str]
    intent: str


class CostCurvePoint(BaseModel):
    cycles: float
    cost_rate: float
    failure_probability: float


class RulInterval(BaseModel):
    mean: float
    lower: float
    upper: float


class CostModelOut(BaseModel):
    preventive_cost: float
    corrective_cost: float
    downtime_cost_per_hour: float
    preventive_downtime_hours: float
    corrective_downtime_hours: float
    total_preventive: float
    total_corrective: float


class EconomicsResponse(BaseModel):
    asset_code: str
    rul: RulInterval
    cycles_flown: float
    cost_model: CostModelOut
    optimal_cycles: float = Field(description="Cycles from now to the cost-optimal intervention")
    optimal_days: float
    recommended_date: datetime
    failure_probability: float = Field(description="P(failure before the optimal time)")
    expected_cost: float
    predictive_cost_rate: float
    run_to_failure_cost_rate: float
    savings_per_cycle_of_life: float
    savings_per_engine_life: float
    savings_fraction: float
    curve: list[CostCurvePoint]


class ModelVersionOut(BaseModel):
    name: str
    version: int
    stage: str
    metrics: dict[str, float]
    created_at: str
    tags: dict[str, str] = Field(default_factory=dict)


class ModelInfo(BaseModel):
    subset: str
    version: str
    model: str | None
    metrics: dict[str, float]
    package_version: str | None
    confidence: float
    n_features: int
    sensors: list[str]
    has_explainer: bool
    registry: list[ModelVersionOut]
