from __future__ import annotations

from datetime import timedelta

import pytest

from smart_maintenance.cmms.auto import (
    Prediction,
    RiskLevel,
    RiskPolicy,
    generate_work_orders,
)
from smart_maintenance.cmms.models import (
    WorkOrderPriority,
    WorkOrderSource,
    WorkOrderStatus,
    WorkOrderType,
)
from smart_maintenance.cmms.workorders import assign, cancel, complete, create_work_order, start

from .conftest import NOW


def pred(unit_id=1, lower=40.0, mean=None, upper=None, mode="hpc_degradation", **kw):
    mean = lower + 10 if mean is None else mean
    upper = mean + 10 if upper is None else upper
    return Prediction(
        unit_id=unit_id, rul_mean=mean, rul_lower=lower, rul_upper=upper, failure_mode=mode, **kw
    )


@pytest.mark.parametrize(
    ("lower", "risk"),
    [
        (0, RiskLevel.CRITICAL),
        (20, RiskLevel.CRITICAL),
        (20.5, RiskLevel.HIGH),
        (50, RiskLevel.HIGH),
        (51, RiskLevel.MEDIUM),
        (100, RiskLevel.MEDIUM),
        (100.1, RiskLevel.LOW),
    ],
)
def test_classify_thresholds(lower, risk):
    assert RiskPolicy().classify(lower) is risk


def test_custom_thresholds_and_priority_mapping():
    policy = RiskPolicy(critical_cycles=5, high_cycles=10, medium_cycles=15)
    assert policy.classify(12) is RiskLevel.MEDIUM
    assert policy.classify(30) is RiskLevel.LOW
    assert policy.priority_for(RiskLevel.CRITICAL) is WorkOrderPriority.CRITICAL
    assert not policy.requires_action(RiskLevel.LOW)
    assert policy.requires_action(RiskLevel.MEDIUM)


def test_due_date_conversion():
    assert RiskPolicy().due_date_for(40, NOW) == NOW + timedelta(days=10)
    assert RiskPolicy(cycles_per_day=8).due_date_for(40, NOW) == NOW + timedelta(days=5)
    assert RiskPolicy().due_date_for(-5, NOW) == NOW


def test_policy_validation():
    with pytest.raises(ValueError):
        RiskPolicy(critical_cycles=60, high_cycles=50)
    with pytest.raises(ValueError):
        RiskPolicy(cycles_per_day=0)


def test_prediction_validation():
    with pytest.raises(ValueError, match="asset_id or a unit_id"):
        Prediction(rul_mean=10, rul_lower=5, rul_upper=15)
    with pytest.raises(ValueError):
        Prediction(unit_id=1, rul_mean=10, rul_lower=12, rul_upper=15)


def test_creates_predictive_work_order(session, plant):
    p = pred(lower=40, mean=55, upper=70, top_factors=["T50 rising", "phi falling"])
    summary = generate_work_orders(session, [p], now=NOW)
    assert summary.as_dict() == {"created": 1, "escalated": 0, "skipped": 0}
    [wo] = summary.created
    assert wo.asset is plant.assets[0]
    assert wo.type is WorkOrderType.PREDICTIVE
    assert wo.source is WorkOrderSource.AI
    assert wo.priority is WorkOrderPriority.HIGH
    assert wo.status is WorkOrderStatus.OPEN
    assert wo.due_date == NOW + timedelta(days=10)
    assert (wo.predicted_rul, wo.rul_lower, wo.rul_upper) == (55, 40, 70)
    assert wo.failure_mode == "hpc_degradation"
    assert wo.required_skill == "borescope"
    assert wo.estimated_hours == 12.0
    assert "- T50 rising" in wo.description and "- phi falling" in wo.description
    assert "ENG-001" in wo.title


def test_reserves_recommended_parts_in_stock(session, plant):
    [wo] = generate_work_orders(session, [pred()], now=NOW).created
    lines = {line.part.sku: line for line in wo.parts}
    assert set(lines) == {"HPC-BLADE", "SEAL-LAB"}
    assert all(line.reserved for line in lines.values())
    assert lines["HPC-BLADE"].quantity == 4
    assert plant.parts["HPC-BLADE"].quantity_reserved == 4
    assert plant.parts["SEAL-LAB"].quantity_available == 0


def test_out_of_stock_and_unknown_parts_are_noted(session, plant):
    policy = RiskPolicy(failure_mode_parts={"x": (("SEAL-LAB", 3), ("NOPE", 1))})
    [wo] = generate_work_orders(session, [pred(mode="X ")], policy, now=NOW).created
    [line] = wo.parts
    assert line.part.sku == "SEAL-LAB" and not line.reserved and line.quantity == 3
    assert plant.parts["SEAL-LAB"].quantity_reserved == 0
    assert "awaiting stock" in wo.notes
    assert "NOPE" in wo.notes
    assert wo.required_skill is None


def test_no_failure_mode_creates_wo_without_parts(session, plant):
    [wo] = generate_work_orders(session, [pred(mode=None)], now=NOW).created
    assert wo.parts == []
    assert wo.failure_mode is None
    assert "unspecified" in wo.description


def test_low_risk_and_unknown_assets_skipped(session, plant):
    summary = generate_work_orders(session, [pred(lower=150), pred(unit_id=999, lower=5)], now=NOW)
    assert summary.created == []
    assert [s.reason for s in summary.skipped] == ["low_risk", "unknown_asset"]


def test_resolves_by_asset_id(session, plant):
    p = Prediction(asset_id=plant.assets[2].id, rul_mean=90, rul_lower=80, rul_upper=99)
    [wo] = generate_work_orders(session, [p], now=NOW).created
    assert wo.asset is plant.assets[2]
    assert wo.priority is WorkOrderPriority.MEDIUM


def test_duplicate_same_or_lower_risk_skipped(session, plant):
    generate_work_orders(session, [pred(lower=40)], now=NOW)
    summary = generate_work_orders(session, [pred(lower=45), pred(lower=90)], now=NOW)
    assert summary.created == [] and summary.escalated == []
    assert [s.reason for s in summary.skipped] == ["duplicate", "duplicate"]


def test_escalates_existing_when_risk_rises(session, plant):
    [wo] = generate_work_orders(session, [pred(lower=90)], now=NOW).created
    assert wo.priority is WorkOrderPriority.MEDIUM
    later = NOW + timedelta(days=1)
    summary = generate_work_orders(session, [pred(lower=10, mean=15, upper=30)], now=later)
    assert summary.escalated == [wo] and summary.created == []
    assert wo.priority is WorkOrderPriority.CRITICAL
    assert wo.due_date == later + timedelta(days=2.5)
    assert (wo.predicted_rul, wo.rul_lower, wo.rul_upper) == (15, 10, 30)
    assert "escalated medium -> critical" in wo.notes


def test_escalation_keeps_earlier_due_date(session, plant):
    [wo] = generate_work_orders(session, [pred(lower=60)], now=NOW).created
    wo.due_date = NOW
    generate_work_orders(session, [pred(lower=30)], now=NOW + timedelta(days=1))
    assert wo.priority is WorkOrderPriority.HIGH
    assert wo.due_date == NOW


def test_escalates_assigned_and_in_progress(session, plant):
    [wo] = generate_work_orders(session, [pred(lower=90, mode=None)], now=NOW).created
    assign(session, wo, plant.mech)
    start(session, wo)
    summary = generate_work_orders(session, [pred(lower=15)], now=NOW)
    assert summary.escalated == [wo]
    assert wo.status is WorkOrderStatus.IN_PROGRESS


def test_same_batch_dedupes(session, plant):
    summary = generate_work_orders(session, [pred(lower=90), pred(lower=10)], now=NOW)
    assert len(summary.created) == 1
    assert summary.escalated == summary.created
    assert summary.created[0].priority is WorkOrderPriority.CRITICAL


@pytest.mark.parametrize("close", ["complete", "cancel"])
def test_closed_work_orders_do_not_block(session, plant, close):
    [wo] = generate_work_orders(session, [pred(lower=40, mode=None)], now=NOW).created
    if close == "complete":
        assign(session, wo, plant.mech)
        start(session, wo)
        complete(session, wo, 1)
    else:
        cancel(session, wo)
    summary = generate_work_orders(session, [pred(lower=40, mode=None)], now=NOW)
    assert len(summary.created) == 1
    assert summary.created[0] is not wo


def test_non_predictive_work_orders_do_not_block(session, plant):
    create_work_order(session, plant.assets[0], "Inspection", wo_type=WorkOrderType.PREVENTIVE)
    summary = generate_work_orders(session, [pred(lower=40, mode=None)], now=NOW)
    assert len(summary.created) == 1


def test_multiple_assets(session, plant):
    preds = [pred(unit_id=1, lower=10), pred(unit_id=2, lower=70), pred(unit_id=3, lower=500)]
    summary = generate_work_orders(session, preds, now=NOW)
    priorities = {wo.asset.unit_id: wo.priority for wo in summary.created}
    assert priorities == {1: WorkOrderPriority.CRITICAL, 2: WorkOrderPriority.MEDIUM}
    assert summary.as_dict() == {"created": 2, "escalated": 0, "skipped": 1}
    numbers = [wo.number for wo in summary.created]
    assert numbers == ["WO-2026-00001", "WO-2026-00002"]
