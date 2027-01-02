"""Application service layer shared by the REST API and the dashboard.

:class:`MaintenancePlatform` wires the trained model bundle to the CMMS, the
maintenance planner, the economics model and the copilot. Every public method
returns plain Python values or pandas frames (never live ORM objects), so the
callers can serialise or render the results without touching a database session.

Typical use::

    platform = MaintenancePlatform.from_settings("FD001")
    fleet = platform.fleet_predictions()
    platform.sync_work_orders()
    plan = platform.build_schedule(horizon_days=14)
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload, sessionmaker

from smart_maintenance.cmms import workorders as wo_service
from smart_maintenance.cmms.auto import Prediction, RiskPolicy, generate_work_orders
from smart_maintenance.cmms.db import (
    init_db,
    make_engine,
    make_session_factory,
    session_scope,
    utcnow,
)
from smart_maintenance.cmms.kpis import TimeWindow, kpi_report
from smart_maintenance.cmms.models import (
    PRIORITY_RANK,
    Asset,
    SparePart,
    Technician,
    WorkOrder,
    WorkOrderPart,
    WorkOrderPriority,
    WorkOrderStatus,
    WorkOrderType,
)
from smart_maintenance.cmms.seed import seed_demo_plant
from smart_maintenance.copilot.assistant import MaintenanceCopilot
from smart_maintenance.copilot.context import AssetSnapshot, FleetContext, WorkOrderSnapshot
from smart_maintenance.copilot.providers import LLMProvider, get_provider
from smart_maintenance.copilot.retrieval import ManualIndex
from smart_maintenance.data.loader import COLUMNS, SENSOR_DESCRIPTIONS, load_split
from smart_maintenance.mlops.drift import DriftReport
from smart_maintenance.mlops.registry import ModelRegistry
from smart_maintenance.scheduler import model as sched
from smart_maintenance.scheduler.costs import (
    CostModel,
    RulDistribution,
    cost_rate,
    failure_probability,
    savings_vs_run_to_failure,
)
from smart_maintenance.scheduler.optimizer import solve
from smart_maintenance.scheduler.report import (
    schedule_to_frame,
    summarize,
    unscheduled_to_frame,
    utilisation_to_frame,
)
from smart_maintenance.serving import ModelBundle

__all__ = [
    "DEFAULT_COST_MODEL",
    "PRIORITY_WEIGHTS",
    "RISK_ORDER",
    "MaintenancePlatform",
    "NotFoundError",
    "PlatformError",
    "ScheduleResult",
    "asset_code_for",
]

logger = logging.getLogger(__name__)

#: Risk levels from most to least urgent.
RISK_ORDER: tuple[str, ...] = ("critical", "high", "medium", "low")

#: Objective weight of each work-order priority in the planner.
PRIORITY_WEIGHTS: dict[WorkOrderPriority, float] = {
    WorkOrderPriority.CRITICAL: 8.0,
    WorkOrderPriority.HIGH: 4.0,
    WorkOrderPriority.MEDIUM: 2.0,
    WorkOrderPriority.LOW: 1.0,
}

#: Failure risk assumed for work orders that carry no RUL prediction (e.g. corrective).
_PRIORITY_RISK: dict[WorkOrderPriority, float] = {
    WorkOrderPriority.CRITICAL: 0.9,
    WorkOrderPriority.HIGH: 0.7,
    WorkOrderPriority.MEDIUM: 0.4,
    WorkOrderPriority.LOW: 0.2,
}

#: Illustrative turbofan economics (USD): a planned module overhaul versus an
#: unplanned engine removal with secondary damage and a longer grounding.
DEFAULT_COST_MODEL = CostModel(
    preventive_cost=250_000.0,
    corrective_cost=900_000.0,
    downtime_cost_per_hour=1_500.0,
    preventive_downtime_hours=72.0,
    corrective_downtime_hours=240.0,
)

_SCHEDULABLE_TYPES = (WorkOrderType.PREDICTIVE, WorkOrderType.CORRECTIVE)
_SCHEDULABLE_STATUSES = (WorkOrderStatus.OPEN, WorkOrderStatus.ASSIGNED)
_RUL_SCALE = 125.0  # RUL cap of the models; maps rul_lower to a risk score in [0, 1]
_UNDETERMINED = "undetermined"


class PlatformError(Exception):
    """Base class for service-layer errors."""


class NotFoundError(PlatformError, LookupError):
    """Raised when an asset, work order or technician does not exist."""

    def __init__(self, kind: str, key: object) -> None:
        self.kind = kind
        self.key = key
        super().__init__(f"{kind} {key!r} not found")


def asset_code_for(unit: int) -> str:
    """Default CMMS code of a C-MAPSS engine unit (``7 -> ENG-007``)."""
    return f"ENG-{int(unit):03d}"


@dataclass
class ScheduleResult:
    """A maintenance plan plus tabular views ready for an API or a dashboard.

    Attributes:
        schedule: Raw optimiser output.
        problem: The planning problem that was solved.
        start: Calendar datetime of day 0.
        frame: One row per planned job segment, enriched with work-order details.
        unscheduled: One row per job segment left out, with the reason.
        utilisation: Per-technician utilisation.
        summary: Human-readable summary.
    """

    schedule: sched.Schedule
    problem: sched.PlanningProblem
    start: datetime
    frame: pd.DataFrame
    unscheduled: pd.DataFrame
    utilisation: pd.DataFrame
    summary: str


@dataclass
class _JobInfo:
    number: str
    asset_code: str
    title: str
    priority: str
    wo_type: str
    status: str
    due_date: datetime | None
    estimated_hours: float
    segments: list[str] = field(default_factory=list)


def _float(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else value


def _factor_list(factors: Any) -> list[dict[str, float | str]]:
    if not isinstance(factors, (list, tuple)):
        return []
    return [{"factor": str(name), "contribution": float(value)} for name, value in factors]


def _factor_text(factors: Any) -> list[str]:
    return [
        f"{item['factor']}: {item['contribution']:+.1f} cycles" for item in _factor_list(factors)
    ]


def _part_line(line: WorkOrderPart) -> dict[str, Any]:
    return {
        "sku": line.part.sku,
        "name": line.part.name,
        "quantity": line.quantity,
        "reserved": bool(line.reserved),
        "consumed": bool(line.consumed),
    }


def work_order_to_dict(work_order: WorkOrder) -> dict[str, Any]:
    """Plain, JSON-friendly view of a work order (call inside an open session)."""
    tech = work_order.technician
    return {
        "number": work_order.number,
        "asset_code": work_order.asset.code,
        "title": work_order.title,
        "description": work_order.description or "",
        "type": str(work_order.type),
        "priority": str(work_order.priority),
        "status": str(work_order.status),
        "source": str(work_order.source),
        "required_skill": work_order.required_skill,
        "predicted_rul": work_order.predicted_rul,
        "rul_lower": work_order.rul_lower,
        "rul_upper": work_order.rul_upper,
        "failure_mode": work_order.failure_mode,
        "due_date": work_order.due_date,
        "technician_id": tech.id if tech else None,
        "technician": tech.name if tech else None,
        "estimated_hours": work_order.estimated_hours,
        "actual_hours": work_order.actual_hours,
        "labour_cost": work_order.labour_cost or 0.0,
        "parts_cost": work_order.parts_cost or 0.0,
        "total_cost": work_order.total_cost,
        "created_at": work_order.created_at,
        "started_at": work_order.started_at,
        "completed_at": work_order.completed_at,
        "notes": work_order.notes,
        "parts": [_part_line(line) for line in work_order.parts],
    }


def technician_to_dict(tech: Technician) -> dict[str, Any]:
    return {
        "id": tech.id,
        "name": tech.name,
        "skills": list(tech.skills or []),
        "shift": str(tech.shift),
        "hourly_rate": tech.hourly_rate,
        "active": bool(tech.active),
    }


def _wo_query():
    return select(WorkOrder).options(
        selectinload(WorkOrder.asset),
        selectinload(WorkOrder.technician),
        selectinload(WorkOrder.parts).selectinload(WorkOrderPart.part),
    )


class MaintenancePlatform:
    """Single entry point to predictions, the CMMS, planning, KPIs, drift and copilot.

    Args:
        bundle: Trained model bundle used to score the fleet.
        session_factory: SQLAlchemy session factory of an initialised CMMS database.
        manual_index: Maintenance manual index for the copilot (default: ``docs/manuals``).
        provider: LLM provider for the copilot (default: :func:`get_provider`).
        fleet_history: Live raw sensor history of the fleet in C-MAPSS columns
            (default: the test split of ``bundle.subset``).
        now: Fixed reference time (naive UTC); ``None`` uses the wall clock.
        risk_policy: Thresholds and work-order defaults for the automatic work orders.
        cost_model: Economics used by :meth:`maintenance_economics`.
        models_dir: Model registry root, used to report registered versions.
    """

    def __init__(
        self,
        bundle: ModelBundle,
        session_factory: sessionmaker[Session],
        manual_index: ManualIndex | None = None,
        provider: LLMProvider | None = None,
        fleet_history: pd.DataFrame | None = None,
        now: datetime | None = None,
        *,
        risk_policy: RiskPolicy | None = None,
        cost_model: CostModel | None = None,
        models_dir: Path | None = None,
    ) -> None:
        self.bundle = bundle
        self.session_factory = session_factory
        self._manual_index = manual_index
        self.provider = provider
        self._history = fleet_history
        self._now = now
        self.risk_policy = risk_policy or RiskPolicy()
        self.cost_model = cost_model or DEFAULT_COST_MODEL
        self.models_dir = Path(models_dir) if models_dir is not None else None
        self._lock = threading.RLock()
        self._predictions: pd.DataFrame | None = None
        self._drift: DriftReport | None = None

    # -- construction -----------------------------------------------------------------
    @classmethod
    def build(
        cls,
        subset: str = "FD001",
        *,
        raw_dir: Path,
        models_dir: Path,
        database_url: str,
        models: tuple[str, ...] = ("linear", "xgboost"),
        n_folds: int = 5,
        train_if_missing: bool = True,
        track: bool = False,
        seed_plant: bool = True,
        now: datetime | None = None,
        manual_index: ManualIndex | None = None,
        provider: LLMProvider | None = None,
    ) -> MaintenancePlatform:
        """Assemble a platform from a raw data folder, a model folder and a database URL.

        Loads the production champion ``rul-<subset>`` from the registry in
        ``models_dir`` (training and registering one when none exists), creates the
        CMMS schema, seeds the demo plant into an empty database with one engine
        asset per C-MAPSS *test* unit, and uses the test trajectories as the live
        fleet history.
        """
        subset = subset.upper()
        raw_dir, models_dir = Path(raw_dir), Path(models_dir)
        bundle = cls._load_or_train(
            subset, raw_dir, models_dir, models, n_folds, train_if_missing, track
        )
        history = load_split(subset, "test", raw_dir)

        engine = make_engine(database_url)
        init_db(engine)
        factory = make_session_factory(engine)
        if seed_plant:
            with session_scope(factory) as session:
                if not session.scalar(select(func.count()).select_from(Asset)):
                    n_units = int(history["unit"].nunique())
                    result = seed_demo_plant(session, n_engines=n_units, now=_midnight(now))
                    logger.info("Seeded demo plant with %d engines", result.assets)

        return cls(
            bundle,
            factory,
            manual_index=manual_index,
            provider=provider,
            fleet_history=history,
            now=now,
            models_dir=models_dir,
        )

    @classmethod
    def from_settings(cls, subset: str = "FD001", **kwargs: Any) -> MaintenancePlatform:
        """Build the platform from :func:`~smart_maintenance.config.get_settings`.

        Honours ``SM_DATA_DIR``, ``SM_MODELS_DIR`` and ``SM_DATABASE_URL``. Keyword
        arguments are forwarded to :meth:`build`.
        """
        from smart_maintenance.config import get_settings

        settings = get_settings()
        kwargs.setdefault("raw_dir", settings.raw_dir)
        kwargs.setdefault("models_dir", settings.models_dir)
        kwargs.setdefault("database_url", settings.database_url)
        return cls.build(subset, **kwargs)

    @staticmethod
    def _load_or_train(
        subset: str,
        raw_dir: Path,
        models_dir: Path,
        models: tuple[str, ...],
        n_folds: int,
        train_if_missing: bool,
        track: bool,
    ) -> ModelBundle:
        name = f"rul-{subset.lower()}"
        registry = ModelRegistry(models_dir)
        champion = registry.champion(name)
        if champion is not None and Path(champion.path).exists():
            logger.info("Loading champion %s v%d", name, champion.version)
            return ModelBundle.load(Path(champion.path))
        if not train_if_missing:
            raise FileNotFoundError(f"No production model {name!r} in {models_dir}")

        from smart_maintenance.training import train_subset

        logger.info("No champion for %s; training %s", name, ", ".join(models))
        result = train_subset(
            subset,
            models=models,
            raw_dir=raw_dir,
            output_dir=models_dir,
            track=track,
            register=True,
            n_folds=n_folds,
        )
        champion = registry.champion(name)
        path = Path(champion.path) if champion is not None else result.bundle_path
        if path is None:
            raise RuntimeError(f"Training {name} produced no bundle")
        return ModelBundle.load(path)

    # -- basics -----------------------------------------------------------------------
    @property
    def now(self) -> datetime:
        """Reference time (naive UTC)."""
        return self._now if self._now is not None else utcnow()

    @property
    def fleet_history(self) -> pd.DataFrame:
        """Raw C-MAPSS-format history of the live fleet."""
        if self._history is None:
            self._history = load_split(self.bundle.subset, "test")
        return self._history

    @property
    def manual_index(self) -> ManualIndex:
        if self._manual_index is None:
            self._manual_index = ManualIndex.from_directory()
        return self._manual_index

    def refresh(self, fleet_history: pd.DataFrame | None = None) -> None:
        """Drop cached predictions (optionally replacing the fleet history)."""
        with self._lock:
            if fleet_history is not None:
                self._history = fleet_history
            self._predictions = None
            self._drift = None

    def _session(self):
        return session_scope(self.session_factory)

    # -- predictions ------------------------------------------------------------------
    def _asset_lookup(self) -> dict[int, tuple[str, str]]:
        with self._session() as session:
            rows = session.execute(
                select(Asset.unit_id, Asset.code, Asset.name).where(Asset.unit_id.is_not(None))
            ).all()
        return {int(unit): (code, name) for unit, code, name in rows}

    def fleet_predictions(self) -> pd.DataFrame:
        """Latest prediction per engine, most urgent first (cached).

        Columns: ``asset_code, asset_name, unit, cycle, rul_mean, rul_lower, rul_upper,
        risk, failure_mode, top_factors`` (a list of ``(description, contribution)``).
        """
        with self._lock:
            if self._predictions is None:
                self._predictions = self._score_fleet()
            return self._predictions.copy()

    def _score_fleet(self) -> pd.DataFrame:
        scored = self.bundle.predict_fleet(self.fleet_history)
        lookup = self._asset_lookup()
        codes = [lookup.get(int(u), (asset_code_for(u), ""))[0] for u in scored["unit"]]
        names = [lookup.get(int(u), ("", f"Turbofan engine #{int(u)}"))[1] for u in scored["unit"]]
        scored.insert(0, "asset_name", names)
        scored.insert(0, "asset_code", codes)
        scored["risk"] = scored["risk"].astype(str)
        rank = scored["risk"].map({r: i for i, r in enumerate(RISK_ORDER)}).fillna(len(RISK_ORDER))
        scored = scored.assign(_rank=rank).sort_values(["_rank", "rul_lower", "asset_code"])
        return scored.drop(columns="_rank").reset_index(drop=True)

    def fleet_summary(self) -> dict[str, Any]:
        """Headline numbers: engines per risk level, mean RUL and the open backlog."""
        fleet = self.fleet_predictions()
        counts = fleet["risk"].value_counts()
        with self._session() as session:
            open_orders = session.scalar(
                select(func.count())
                .select_from(WorkOrder)
                .where(WorkOrder.status.in_(list(_active_statuses())))
            )
        return {
            "engines": len(fleet),
            "risk_counts": {level: int(counts.get(level, 0)) for level in RISK_ORDER},
            "mean_rul": float(fleet["rul_mean"].mean()) if len(fleet) else None,
            "min_rul_lower": float(fleet["rul_lower"].min()) if len(fleet) else None,
            "open_work_orders": int(open_orders or 0),
            "model_version": self.bundle.version,
        }

    def prediction_for(self, code: str) -> dict[str, Any]:
        """Latest prediction of one engine as a dict."""
        fleet = self.fleet_predictions()
        match = fleet[fleet["asset_code"].str.upper() == code.strip().upper()]
        if match.empty:
            raise NotFoundError("asset", code)
        return match.iloc[0].to_dict()

    def predict_history(self, history: pd.DataFrame, n_factors: int = 3) -> pd.DataFrame:
        """Score ad-hoc raw sensor history (C-MAPSS columns), one row per unit.

        Raises:
            ValueError: if columns are missing or the frame is empty.
        """
        missing = [c for c in COLUMNS if c not in history.columns]
        if missing:
            raise ValueError(f"missing columns: {', '.join(missing)}")
        if history.empty:
            raise ValueError("history must contain at least one row")
        frame = history[COLUMNS].copy()
        frame[["unit", "cycle"]] = frame[["unit", "cycle"]].astype(int)
        frame = frame.sort_values(["unit", "cycle"]).reset_index(drop=True)
        out = self.bundle.predict_fleet(frame, n_factors=n_factors)
        out["risk"] = out["risk"].astype(str)
        return out

    # -- assets -----------------------------------------------------------------------
    def list_assets(self) -> list[dict[str, Any]]:
        with self._session() as session:
            assets = session.scalars(select(Asset).order_by(Asset.code)).all()
            return [self._asset_dict(a) for a in assets]

    @staticmethod
    def _asset_dict(asset: Asset) -> dict[str, Any]:
        line = asset.line
        return {
            "code": asset.code,
            "name": asset.name,
            "unit_id": asset.unit_id,
            "asset_type": asset.asset_type,
            "criticality": asset.criticality,
            "status": str(asset.status),
            "install_date": asset.install_date,
            "line": line.name if line else None,
            "area": line.area.name if line and line.area else None,
        }

    def asset_detail(self, code: str) -> dict[str, Any]:
        """Prediction, sensor history, top factors and open work orders of one engine."""
        prediction = self.prediction_for(code)
        code = prediction["asset_code"]
        with self._session() as session:
            asset = session.scalar(select(Asset).where(Asset.code == code))
            info = self._asset_dict(asset) if asset is not None else {"code": code}
            orders: list[dict[str, Any]] = []
            if asset is not None:
                stmt = _wo_query().where(WorkOrder.asset_id == asset.id).order_by(WorkOrder.id)
                orders = [work_order_to_dict(w) for w in session.scalars(stmt) if w.is_active]
        unit = int(prediction["unit"])
        history = self.fleet_history
        history = history[history["unit"] == unit].sort_values("cycle").reset_index(drop=True)
        sensors = list(self.bundle.pipeline.sensors)
        return {
            "asset": info,
            "prediction": {k: v for k, v in prediction.items() if k != "top_factors"},
            "top_factors": _factor_list(prediction.get("top_factors")),
            "history": history,
            "sensors": sensors,
            "sensor_descriptions": {s: SENSOR_DESCRIPTIONS.get(s, s) for s in sensors},
            "open_work_orders": orders,
        }

    # -- work orders ------------------------------------------------------------------
    def list_work_orders(
        self,
        *,
        status: str | Sequence[str] | None = None,
        asset_code: str | None = None,
        priority: str | None = None,
        active_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Work orders, newest first, optionally filtered."""
        stmt = _wo_query().order_by(WorkOrder.created_at.desc(), WorkOrder.id.desc())
        if status:
            statuses = [status] if isinstance(status, str) else list(status)
            stmt = stmt.where(WorkOrder.status.in_([WorkOrderStatus(s) for s in statuses]))
        if active_only:
            stmt = stmt.where(WorkOrder.status.in_(list(_active_statuses())))
        if priority:
            stmt = stmt.where(WorkOrder.priority == WorkOrderPriority(priority))
        if asset_code:
            stmt = stmt.join(WorkOrder.asset).where(Asset.code == asset_code.upper())
        with self._session() as session:
            return [work_order_to_dict(w) for w in session.scalars(stmt)]

    def work_orders_frame(self, **filters: Any) -> pd.DataFrame:
        """:meth:`list_work_orders` as a DataFrame (parts and notes omitted)."""
        rows = self.list_work_orders(**filters)
        frame = pd.DataFrame(rows)
        if frame.empty:
            return frame
        return frame.drop(columns=["parts", "description", "notes"])

    @staticmethod
    def _get_wo(session: Session, number: str) -> WorkOrder:
        work_order = session.scalar(_wo_query().where(WorkOrder.number == number))
        if work_order is None:
            raise NotFoundError("work order", number)
        return work_order

    def get_work_order(self, number: str) -> dict[str, Any]:
        with self._session() as session:
            return work_order_to_dict(self._get_wo(session, number))

    def create_work_order(
        self,
        asset_code: str,
        title: str,
        *,
        description: str = "",
        wo_type: str = WorkOrderType.CORRECTIVE.value,
        priority: str = WorkOrderPriority.MEDIUM.value,
        required_skill: str | None = None,
        estimated_hours: float | None = None,
        due_date: datetime | None = None,
    ) -> dict[str, Any]:
        """Create a manual work order."""
        with self._session() as session:
            asset = session.scalar(select(Asset).where(Asset.code == asset_code.upper()))
            if asset is None:
                raise NotFoundError("asset", asset_code)
            work_order = wo_service.create_work_order(
                session,
                asset,
                title,
                description=description,
                wo_type=WorkOrderType(wo_type),
                priority=WorkOrderPriority(priority),
                required_skill=required_skill.strip().lower() if required_skill else None,
                estimated_hours=estimated_hours,
                due_date=due_date,
                now=self.now,
            )
            return work_order_to_dict(work_order)

    def assign_work_order(self, number: str, technician_id: int) -> dict[str, Any]:
        with self._session() as session:
            work_order = self._get_wo(session, number)
            tech = session.get(Technician, technician_id)
            if tech is None:
                raise NotFoundError("technician", technician_id)
            wo_service.assign(session, work_order, tech)
            return work_order_to_dict(work_order)

    def start_work_order(self, number: str) -> dict[str, Any]:
        with self._session() as session:
            work_order = self._get_wo(session, number)
            wo_service.start(session, work_order, now=self.now)
            return work_order_to_dict(work_order)

    def complete_work_order(
        self, number: str, actual_hours: float, notes: str | None = None
    ) -> dict[str, Any]:
        with self._session() as session:
            work_order = self._get_wo(session, number)
            wo_service.complete(session, work_order, actual_hours, now=self.now, notes=notes)
            return work_order_to_dict(work_order)

    def cancel_work_order(self, number: str, reason: str | None = None) -> dict[str, Any]:
        with self._session() as session:
            work_order = self._get_wo(session, number)
            wo_service.cancel(session, work_order, reason=reason)
            return work_order_to_dict(work_order)

    def list_technicians(self, active_only: bool = True) -> list[dict[str, Any]]:
        stmt = select(Technician).order_by(Technician.id)
        if active_only:
            stmt = stmt.where(Technician.active.is_(True))
        with self._session() as session:
            return [technician_to_dict(t) for t in session.scalars(stmt)]

    def sync_work_orders(self) -> dict[str, Any]:
        """Turn the current fleet predictions into predictive work orders.

        Idempotent: an engine that already has an active predictive work order is
        skipped, unless its risk increased, in which case that order is escalated.
        """
        predictions = [
            Prediction(
                rul_mean=float(row.rul_mean),
                rul_lower=float(row.rul_lower),
                rul_upper=float(row.rul_upper),
                unit_id=int(row.unit),
                failure_mode=None
                if row.failure_mode in (None, _UNDETERMINED)
                else str(row.failure_mode),
                top_factors=tuple(_factor_text(row.top_factors)),
            )
            for row in self.fleet_predictions().itertuples(index=False)
        ]
        with self._session() as session:
            summary = generate_work_orders(session, predictions, self.risk_policy, now=self.now)
            reasons: dict[str, int] = {}
            for skipped in summary.skipped:
                reasons[skipped.reason] = reasons.get(skipped.reason, 0) + 1
            return {
                **summary.as_dict(),
                "created_numbers": [w.number for w in summary.created],
                "escalated_numbers": [w.number for w in summary.escalated],
                "skipped_reasons": reasons,
            }

    # -- planning ---------------------------------------------------------------------
    def build_schedule(
        self,
        horizon_days: int = 14,
        time_limit_s: float = 10.0,
        *,
        method: str = "auto",
        shift_hours: float = 8.0,
        shift_start_hour: float = 8.0,
    ) -> ScheduleResult:
        """Plan the open and assigned predictive and corrective work orders.

        Work orders longer than one shift are split into ``shift_hours`` segments
        (``WO-...#1``, ``WO-...#2``) that the planner places on different days; shifts
        start at ``shift_start_hour`` o'clock in the returned frame.
        Unreserved spare parts are allocated to the most urgent orders first; an
        order whose parts are not in stock is released after the part lead time.
        """
        if shift_hours <= 0:
            raise ValueError("shift_hours must be positive")
        start = _midnight(self.now)
        with self._session() as session:
            orders = list(
                session.scalars(
                    _wo_query().where(
                        WorkOrder.type.in_(_SCHEDULABLE_TYPES),
                        WorkOrder.status.in_(_SCHEDULABLE_STATUSES),
                    )
                )
            )
            orders.sort(
                key=lambda w: (
                    -PRIORITY_RANK[WorkOrderPriority(w.priority)],
                    w.due_date or datetime.max,
                    w.number,
                )
            )
            stock = {p.id: p.quantity_available for p in session.scalars(select(SparePart)).all()}
            jobs: list[sched.Job] = []
            info: dict[str, _JobInfo] = {}
            for work_order in orders:
                new_jobs, job_info = self._jobs_for(work_order, start, stock, shift_hours)
                jobs.extend(new_jobs)
                for job in new_jobs:
                    info[job.id] = job_info
            technicians = [
                sched.Technician(
                    id=t.name,
                    skills=frozenset(s.strip().lower() for s in (t.skills or [])),
                    capacity_hours=shift_hours,
                )
                for t in session.scalars(
                    select(Technician).where(Technician.active.is_(True)).order_by(Technician.id)
                )
            ]

        problem = sched.PlanningProblem(
            jobs=tuple(jobs), technicians=tuple(technicians), horizon_days=horizon_days
        )
        schedule = solve(problem, time_limit_s=time_limit_s, method=method)
        return ScheduleResult(
            schedule=schedule,
            problem=problem,
            start=start,
            frame=self._enrich(schedule_to_frame(schedule, shift_start_hour), problem, info, start),
            unscheduled=self._enrich_unscheduled(unscheduled_to_frame(schedule), info),
            utilisation=utilisation_to_frame(schedule),
            summary=summarize(schedule),
        )

    def _jobs_for(
        self,
        work_order: WorkOrder,
        start: datetime,
        stock: dict[int, int],
        shift_hours: float,
    ) -> tuple[list[sched.Job], _JobInfo]:
        priority = WorkOrderPriority(work_order.priority)
        hours = float(work_order.estimated_hours or 4.0)
        if hours <= 0:
            hours = 1.0
        due_day = None
        if work_order.due_date is not None:
            due_day = max(0, math.floor((work_order.due_date - start).total_seconds() / 86400))
        if work_order.rul_lower is not None:
            risk = min(1.0, max(0.0, 1.0 - float(work_order.rul_lower) / _RUL_SCALE))
        else:
            risk = _PRIORITY_RISK[priority]
        parts_day = 0
        for line in work_order.parts:
            if line.reserved or line.consumed:
                continue
            if stock.get(line.part_id, 0) >= line.quantity:
                stock[line.part_id] -= line.quantity
            else:
                parts_day = max(parts_day, int(line.part.lead_time_days or 0))

        n_segments = max(1, math.ceil(hours / shift_hours - 1e-9))
        job_info = _JobInfo(
            number=work_order.number,
            asset_code=work_order.asset.code,
            title=work_order.title,
            priority=str(priority),
            wo_type=str(work_order.type),
            status=str(work_order.status),
            due_date=work_order.due_date,
            estimated_hours=hours,
        )
        jobs = []
        remaining = hours
        for i in range(n_segments):
            duration = min(shift_hours, remaining)
            remaining -= duration
            job_id = work_order.number if n_segments == 1 else f"{work_order.number}#{i + 1}"
            jobs.append(
                sched.Job(
                    id=job_id,
                    asset_id=work_order.asset.code,
                    duration_hours=duration,
                    required_skill=(work_order.required_skill or "mechanical").strip().lower(),
                    priority=PRIORITY_WEIGHTS[priority],
                    due_day=due_day,
                    risk=risk,
                    parts_available_day=parts_day,
                )
            )
            job_info.segments.append(job_id)
        return jobs, job_info

    @staticmethod
    def _enrich(
        frame: pd.DataFrame,
        problem: sched.PlanningProblem,
        info: dict[str, _JobInfo],
        start: datetime,
    ) -> pd.DataFrame:
        extra_cols = [
            "work_order",
            "title",
            "priority",
            "type",
            "required_skill",
            "due_day",
            "days_late",
            "risk",
            "start",
            "finish",
        ]
        if frame.empty:
            return frame.reindex(columns=[*frame.columns, *extra_cols])
        jobs = {j.id: j for j in problem.jobs}
        frame = frame.copy()
        frame["work_order"] = [info[j].number for j in frame["job_id"]]
        frame["title"] = [info[j].title for j in frame["job_id"]]
        frame["priority"] = [info[j].priority for j in frame["job_id"]]
        frame["type"] = [info[j].wo_type for j in frame["job_id"]]
        frame["required_skill"] = [jobs[j].required_skill for j in frame["job_id"]]
        frame["due_day"] = [jobs[j].due_day for j in frame["job_id"]]
        frame["days_late"] = [
            jobs[j].lateness(int(d)) for j, d in zip(frame["job_id"], frame["day"], strict=True)
        ]
        frame["risk"] = [jobs[j].risk for j in frame["job_id"]]
        frame["start"] = [
            start + timedelta(days=int(d), hours=float(h))
            for d, h in zip(frame["day"], frame["start_hour"], strict=True)
        ]
        frame["finish"] = [
            start + timedelta(days=int(d), hours=float(h))
            for d, h in zip(frame["day"], frame["end_hour"], strict=True)
        ]
        return frame

    @staticmethod
    def _enrich_unscheduled(frame: pd.DataFrame, info: dict[str, _JobInfo]) -> pd.DataFrame:
        frame = frame.copy()
        frame["work_order"] = [info[j].number for j in frame["job_id"]]
        frame["asset_code"] = [info[j].asset_code for j in frame["job_id"]]
        frame["priority"] = [info[j].priority for j in frame["job_id"]]
        return frame

    # -- KPIs, drift, model -----------------------------------------------------------
    def kpis(self, window_days: int = 365) -> dict[str, Any]:
        """Fleet reliability and maintenance KPIs over the last ``window_days``."""
        if window_days <= 0:
            raise ValueError("window_days must be positive")
        window = TimeWindow.last_days(window_days, end=self.now)
        with self._session() as session:
            report = kpi_report(session, window)
        rel, backlog, costs, planned = (
            report.reliability,
            report.backlog,
            report.costs,
            report.planned,
        )
        return {
            "window": {"start": window.start, "end": window.end, "days": window_days},
            "reliability": asdict(rel),
            "backlog": {
                "total": backlog.total,
                "overdue": backlog.overdue,
                "by_priority": {str(k): v for k, v in backlog.by_priority.items()},
            },
            "costs": {
                "work_orders": costs.work_orders,
                "labour_cost": costs.labour_cost,
                "parts_cost": costs.parts_cost,
                "total_cost": costs.total_cost,
                "by_type": {str(k): v for k, v in costs.by_type.items()},
            },
            "planned": {
                "planned": planned.planned,
                "unplanned": planned.unplanned,
                "ratio": planned.ratio,
            },
        }

    def drift_report(self) -> DriftReport | None:
        """Input drift of the live fleet against the training reference (cached)."""
        monitor = self.bundle.drift_monitor
        if monitor is None:
            return None
        with self._lock:
            if self._drift is None:
                self._drift = monitor.check(self.bundle.featurise(self.fleet_history))
            return self._drift

    def model_info(self) -> dict[str, Any]:
        """Bundle metadata and the registry history of this subset's model."""
        meta = dict(self.bundle.metadata)
        info: dict[str, Any] = {
            "subset": self.bundle.subset,
            "version": self.bundle.version,
            "model": meta.get("model"),
            "metrics": {k: float(v) for k, v in dict(meta.get("metrics", {})).items()},
            "package_version": meta.get("package_version"),
            "confidence": float(self.bundle.conformal.confidence),
            "n_features": len(self.bundle.pipeline.features),
            "sensors": list(self.bundle.pipeline.sensors),
            "has_explainer": self.bundle.explainer is not None,
            "leaderboard": list(meta.get("leaderboard", [])),
            "registry": [],
        }
        if self.models_dir is not None:
            registry = ModelRegistry(self.models_dir)
            info["registry"] = [
                asdict(v) for v in registry.versions(f"rul-{self.bundle.subset.lower()}")
            ]
        return info

    # -- copilot ----------------------------------------------------------------------
    def fleet_context(self) -> FleetContext:
        """Copilot view of the fleet: predictions plus every work order."""
        assets = [
            AssetSnapshot(
                asset_code=row.asset_code,
                unit_id=int(row.unit),
                rul_mean=float(row.rul_mean),
                rul_lower=float(row.rul_lower),
                rul_upper=float(row.rul_upper),
                risk=str(row.risk),
                failure_mode=None if row.failure_mode is None else str(row.failure_mode),
                top_factors=[(str(n), float(v)) for n, v in (row.top_factors or [])],
            )
            for row in self.fleet_predictions().itertuples(index=False)
        ]
        with self._session() as session:
            orders = [
                WorkOrderSnapshot(
                    number=w.number,
                    asset_code=w.asset.code,
                    status=str(w.status),
                    priority=str(w.priority),
                    due_date=w.due_date.date() if w.due_date else None,
                    technician=w.technician.name if w.technician else None,
                )
                for w in session.scalars(_wo_query().order_by(WorkOrder.id))
            ]
        return FleetContext(assets, orders)

    def copilot(self) -> MaintenanceCopilot:
        """A copilot grounded in the current predictions, work orders and manuals."""
        provider = self.provider if self.provider is not None else get_provider()
        return MaintenanceCopilot(
            provider=provider, manual_index=self.manual_index, fleet_context=self.fleet_context()
        )

    # -- economics --------------------------------------------------------------------
    def maintenance_economics(
        self, code: str, cost_model: CostModel | None = None, curve_points: int = 40
    ) -> dict[str, Any]:
        """Optimal maintenance time and savings versus run-to-failure for one engine.

        The RUL interval becomes a zero-truncated normal time-to-failure; the
        optimum minimises the expected cost per cycle of useful life, counting the
        cycles already flown. Times are in cycles and converted to days with the
        risk policy's ``cycles_per_day``.
        """
        costs = cost_model or self.cost_model
        pred = self.prediction_for(code)
        rul = _distribution(
            float(pred["rul_mean"]),
            float(pred["rul_lower"]),
            float(pred["rul_upper"]),
            float(self.bundle.conformal.confidence),
        )
        elapsed = float(pred["cycle"])
        end = rul.mean + 4.0 * rul.sigma
        report = savings_vs_run_to_failure(rul, costs, elapsed=elapsed, step=max(1.0, end / 100))
        plan = report.plan
        cycles_per_day = self.risk_policy.cycles_per_day
        days = plan.time / cycles_per_day
        grid = [end * (i + 1) / curve_points for i in range(curve_points)]
        curve = [
            {
                "cycles": t,
                "cost_rate": cost_rate(rul, costs, t, elapsed),
                "failure_probability": failure_probability(rul, t),
            }
            for t in grid
        ]
        return {
            "asset_code": pred["asset_code"],
            "rul": {"mean": rul.mean, "lower": rul.lower, "upper": rul.upper},
            "cycles_flown": elapsed,
            "cost_model": {
                **asdict(costs),
                "total_preventive": costs.total_preventive,
                "total_corrective": costs.total_corrective,
            },
            "optimal_cycles": plan.time,
            "optimal_days": days,
            "recommended_date": _midnight(self.now) + timedelta(days=math.floor(days)),
            "failure_probability": plan.failure_probability,
            "expected_cost": plan.expected_cost,
            "predictive_cost_rate": report.predictive_cost_rate,
            "run_to_failure_cost_rate": report.run_to_failure_cost_rate,
            "savings_per_cycle_of_life": report.savings_per_unit_time,
            "savings_per_engine_life": report.savings_per_cycle,
            "savings_fraction": report.savings_fraction,
            "curve": curve,
        }


def _active_statuses() -> Iterable[WorkOrderStatus]:
    return (WorkOrderStatus.OPEN, WorkOrderStatus.ASSIGNED, WorkOrderStatus.IN_PROGRESS)


def _midnight(moment: datetime | None) -> datetime:
    moment = moment or utcnow()
    return datetime.combine(moment.date(), time.min)


def _distribution(mean: float, lower: float, upper: float, confidence: float) -> RulDistribution:
    """RUL distribution, widened to a minimal interval when the model is degenerate."""
    lower = min(lower, mean)
    upper = max(upper, mean)
    if upper - lower < 1.0:
        lower, upper = max(0.0, mean - 0.5), mean + 0.5
        lower = min(lower, mean)
    if mean <= 0:
        mean, upper = 0.5, max(upper, 1.0)
    return RulDistribution(mean=mean, lower=lower, upper=upper, confidence=confidence)
