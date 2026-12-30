"""Risk classification and automatic predictive work orders from RUL predictions.

The pessimistic end of the predicted remaining-useful-life interval (``rul_lower``)
drives the risk level, so uncertain predictions are acted upon earlier. Each risk
level maps to a work-order priority and a due date derived from cycles to days.
"""

from __future__ import annotations

import enum
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from types import MappingProxyType

from sqlalchemy import select
from sqlalchemy.orm import Session

from smart_maintenance.cmms.db import utcnow
from smart_maintenance.cmms.inventory import add_unreserved_line, get_part_by_sku, reserve_part
from smart_maintenance.cmms.models import (
    ACTIVE_STATUSES,
    PRIORITY_RANK,
    Asset,
    WorkOrder,
    WorkOrderPriority,
    WorkOrderSource,
    WorkOrderType,
)
from smart_maintenance.cmms.workorders import create_work_order

__all__ = [
    "DEFAULT_FAILURE_MODE_PARTS",
    "DEFAULT_FAILURE_MODE_SKILLS",
    "GenerationSummary",
    "Prediction",
    "RiskLevel",
    "RiskPolicy",
    "SkippedPrediction",
    "generate_work_orders",
]


class RiskLevel(enum.StrEnum):
    """Failure risk derived from the predicted remaining useful life."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


_RISK_TO_PRIORITY: dict[RiskLevel, WorkOrderPriority] = {
    RiskLevel.CRITICAL: WorkOrderPriority.CRITICAL,
    RiskLevel.HIGH: WorkOrderPriority.HIGH,
    RiskLevel.MEDIUM: WorkOrderPriority.MEDIUM,
    RiskLevel.LOW: WorkOrderPriority.LOW,
}

#: Recommended spare parts (SKU, quantity) per failure mode.
DEFAULT_FAILURE_MODE_PARTS: Mapping[str, tuple[tuple[str, int], ...]] = MappingProxyType(
    {
        "hpc_degradation": (("HPC-BLADE", 4), ("SEAL-LAB", 1)),
        "fan_degradation": (("FAN-BLADE", 2), ("BRG-MAIN", 1)),
        "hpt_degradation": (("HPT-BLADE", 2), ("SNS-EGT", 1)),
        "bearing_wear": (("BRG-MAIN", 1), ("BRG-ROLLER", 1), ("SEAL-OIL", 1), ("FLT-OIL", 1)),
        "combustor_fault": (("FUEL-NOZ", 2),),
        "sensor_fault": (("SNS-EGT", 1), ("SNS-PRS", 1)),
    }
)

#: Skill a technician needs to service each failure mode.
DEFAULT_FAILURE_MODE_SKILLS: Mapping[str, str] = MappingProxyType(
    {
        "hpc_degradation": "borescope",
        "fan_degradation": "mechanical",
        "hpt_degradation": "borescope",
        "bearing_wear": "vibration",
        "combustor_fault": "mechanical",
        "sensor_fault": "electrical",
    }
)

_DEFAULT_HOURS: Mapping[RiskLevel, float] = MappingProxyType(
    {RiskLevel.CRITICAL: 16.0, RiskLevel.HIGH: 12.0, RiskLevel.MEDIUM: 8.0, RiskLevel.LOW: 4.0}
)


@dataclass(frozen=True, slots=True)
class Prediction:
    """A remaining-useful-life prediction for one asset.

    Identify the asset with either ``asset_id`` (CMMS key) or ``unit_id`` (C-MAPSS
    engine number). RUL values are in operating cycles.
    """

    rul_mean: float
    rul_lower: float
    rul_upper: float
    asset_id: int | None = None
    unit_id: int | None = None
    failure_mode: str | None = None
    top_factors: Sequence[str] = ()

    def __post_init__(self) -> None:
        if self.asset_id is None and self.unit_id is None:
            raise ValueError("Prediction needs an asset_id or a unit_id")
        if not self.rul_lower <= self.rul_mean <= self.rul_upper:
            raise ValueError("Expected rul_lower <= rul_mean <= rul_upper")


@dataclass(frozen=True, slots=True)
class RiskPolicy:
    """Thresholds (in cycles, applied to ``rul_lower``) and work-order defaults."""

    critical_cycles: float = 20
    high_cycles: float = 50
    medium_cycles: float = 100
    cycles_per_day: float = 4.0
    failure_mode_parts: Mapping[str, Sequence[tuple[str, int]]] = field(
        default_factory=lambda: DEFAULT_FAILURE_MODE_PARTS
    )
    failure_mode_skills: Mapping[str, str] = field(
        default_factory=lambda: DEFAULT_FAILURE_MODE_SKILLS
    )
    estimated_hours: Mapping[RiskLevel, float] = field(default_factory=lambda: _DEFAULT_HOURS)

    def __post_init__(self) -> None:
        if not 0 <= self.critical_cycles <= self.high_cycles <= self.medium_cycles:
            raise ValueError("Expected 0 <= critical_cycles <= high_cycles <= medium_cycles")
        if self.cycles_per_day <= 0:
            raise ValueError("cycles_per_day must be positive")

    def classify(self, rul_lower: float) -> RiskLevel:
        """Map the lower RUL bound to a risk level."""
        if rul_lower <= self.critical_cycles:
            return RiskLevel.CRITICAL
        if rul_lower <= self.high_cycles:
            return RiskLevel.HIGH
        if rul_lower <= self.medium_cycles:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW

    @staticmethod
    def requires_action(risk: RiskLevel) -> bool:
        """Only medium risk and above produce work orders."""
        return risk is not RiskLevel.LOW

    @staticmethod
    def priority_for(risk: RiskLevel) -> WorkOrderPriority:
        """Work-order priority for a risk level."""
        return _RISK_TO_PRIORITY[risk]

    def due_date_for(self, rul_lower: float, now: datetime) -> datetime:
        """Latest date to act: the lower RUL bound converted from cycles to days."""
        return now + timedelta(days=max(rul_lower, 0.0) / self.cycles_per_day)


@dataclass(frozen=True, slots=True)
class SkippedPrediction:
    """A prediction that did not create or escalate a work order, with the reason."""

    prediction: Prediction
    reason: str


@dataclass(slots=True)
class GenerationSummary:
    """Outcome of :func:`generate_work_orders`."""

    created: list[WorkOrder] = field(default_factory=list)
    escalated: list[WorkOrder] = field(default_factory=list)
    skipped: list[SkippedPrediction] = field(default_factory=list)

    def as_dict(self) -> dict[str, int]:
        """Counts per outcome, convenient for logs and APIs."""
        return {
            "created": len(self.created),
            "escalated": len(self.escalated),
            "skipped": len(self.skipped),
        }


def _resolve_asset(session: Session, prediction: Prediction) -> Asset | None:
    if prediction.asset_id is not None:
        return session.get(Asset, prediction.asset_id)
    return session.scalar(select(Asset).where(Asset.unit_id == prediction.unit_id))


def _active_predictive(session: Session, asset: Asset) -> WorkOrder | None:
    stmt = (
        select(WorkOrder)
        .where(
            WorkOrder.asset_id == asset.id,
            WorkOrder.type == WorkOrderType.PREDICTIVE,
            WorkOrder.status.in_(ACTIVE_STATUSES),
        )
        .order_by(WorkOrder.created_at.desc(), WorkOrder.id.desc())
        .limit(1)
    )
    return session.scalar(stmt)


def _normalise_mode(failure_mode: str | None) -> str | None:
    return failure_mode.strip().lower() if failure_mode and failure_mode.strip() else None


def _describe(prediction: Prediction, risk: RiskLevel, mode: str | None) -> str:
    lines = [
        f"Predicted RUL {prediction.rul_mean:.0f} cycles "
        f"(interval {prediction.rul_lower:.0f}-{prediction.rul_upper:.0f}).",
        f"Risk level: {risk}.",
        f"Suspected failure mode: {mode or 'unspecified'}.",
    ]
    if prediction.top_factors:
        lines.append("Top contributing factors:")
        lines.extend(f"- {factor}" for factor in prediction.top_factors)
    return "\n".join(lines)


def _attach_parts(
    session: Session, work_order: WorkOrder, mode: str | None, policy: RiskPolicy
) -> None:
    if mode is None:
        return
    for sku, quantity in policy.failure_mode_parts.get(mode, ()):
        part = get_part_by_sku(session, sku)
        if part is None:
            work_order.add_note(f"Recommended part {sku} is not in the catalogue.")
        elif part.quantity_available >= quantity:
            reserve_part(session, work_order, part, quantity)
        else:
            add_unreserved_line(work_order, part, quantity)
            work_order.add_note(
                f"Part {sku} x{quantity} awaiting stock "
                f"(available {part.quantity_available}, lead time {part.lead_time_days} d)."
            )


def _escalate(
    existing: WorkOrder,
    prediction: Prediction,
    risk: RiskLevel,
    policy: RiskPolicy,
    now: datetime,
) -> None:
    previous = existing.priority
    existing.priority = policy.priority_for(risk)
    new_due = policy.due_date_for(prediction.rul_lower, now)
    if existing.due_date is None or new_due < existing.due_date:
        existing.due_date = new_due
    existing.predicted_rul = prediction.rul_mean
    existing.rul_lower = prediction.rul_lower
    existing.rul_upper = prediction.rul_upper
    existing.add_note(
        f"{now:%Y-%m-%d %H:%M} escalated {previous} -> {existing.priority}: "
        f"RUL lower bound {prediction.rul_lower:.0f} cycles."
    )


def generate_work_orders(
    session: Session,
    predictions: Iterable[Prediction],
    policy: RiskPolicy | None = None,
    *,
    now: datetime | None = None,
) -> GenerationSummary:
    """Turn RUL predictions into predictive work orders.

    For every prediction:

    * unknown asset or low risk -> skipped;
    * an active (open/assigned/in_progress) predictive work order already exists ->
      its priority is escalated when the new risk is higher, otherwise skipped;
    * otherwise a new AI-sourced predictive work order is created, with the top
      factors in its description and the recommended spare parts reserved when
      in stock (or listed as awaiting stock).

    The caller owns the transaction; objects are flushed but not committed.
    """
    policy = policy or RiskPolicy()
    now = now or utcnow()
    summary = GenerationSummary()

    for prediction in predictions:
        asset = _resolve_asset(session, prediction)
        if asset is None:
            summary.skipped.append(SkippedPrediction(prediction, "unknown_asset"))
            continue

        risk = policy.classify(prediction.rul_lower)
        if not policy.requires_action(risk):
            summary.skipped.append(SkippedPrediction(prediction, "low_risk"))
            continue

        priority = policy.priority_for(risk)
        existing = _active_predictive(session, asset)
        if existing is not None:
            if PRIORITY_RANK[priority] > PRIORITY_RANK[existing.priority]:
                _escalate(existing, prediction, risk, policy, now)
                session.flush()
                summary.escalated.append(existing)
            else:
                summary.skipped.append(SkippedPrediction(prediction, "duplicate"))
            continue

        mode = _normalise_mode(prediction.failure_mode)
        work_order = create_work_order(
            session,
            asset,
            f"Predictive maintenance {asset.code}: {mode or 'degradation'} ({risk} risk)",
            description=_describe(prediction, risk, mode),
            wo_type=WorkOrderType.PREDICTIVE,
            priority=priority,
            source=WorkOrderSource.AI,
            due_date=policy.due_date_for(prediction.rul_lower, now),
            required_skill=policy.failure_mode_skills.get(mode) if mode else None,
            estimated_hours=policy.estimated_hours.get(risk),
            predicted_rul=prediction.rul_mean,
            rul_lower=prediction.rul_lower,
            rul_upper=prediction.rul_upper,
            failure_mode=mode,
            now=now,
        )
        _attach_parts(session, work_order, mode, policy)
        session.flush()
        summary.created.append(work_order)

    return summary
