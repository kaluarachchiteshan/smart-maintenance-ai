"""End-to-end tests of the application service layer on synthetic C-MAPSS data."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from smart_maintenance.cmms.workorders import AssignmentError, InvalidTransitionError
from smart_maintenance.copilot.providers import OfflineProvider
from smart_maintenance.data.loader import COLUMNS, load_split
from smart_maintenance.mlops.drift import DriftReport
from smart_maintenance.platform import (
    RISK_ORDER,
    MaintenancePlatform,
    NotFoundError,
    asset_code_for,
)
from smart_maintenance.scheduler.model import UnscheduledReason

NOW = datetime(2027, 1, 1, 9, 0)
N_UNITS = 12


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    from conftest import write_subset

    raw = tmp_path_factory.mktemp("raw")
    write_subset(raw, n_units=N_UNITS)
    models = tmp_path_factory.mktemp("models")
    # Train and register the champion once; every test then loads it.
    MaintenancePlatform.build(
        raw_dir=raw,
        models_dir=models,
        database_url="sqlite://",
        models=("linear",),
        n_folds=3,
        seed_plant=False,
    )
    return raw, models


@pytest.fixture
def platform(dirs):
    raw, models = dirs
    return MaintenancePlatform.build(
        raw_dir=raw,
        models_dir=models,
        database_url="sqlite://",
        train_if_missing=False,
        now=NOW,
        provider=OfflineProvider(),
    )


def test_fleet_predictions_one_row_per_engine_sorted_by_risk(platform):
    fleet = platform.fleet_predictions()
    assert len(fleet) == N_UNITS
    assert list(fleet.columns[:4]) == ["asset_code", "asset_name", "unit", "cycle"]
    assert set(fleet["asset_code"]) == {asset_code_for(u) for u in range(1, N_UNITS + 1)}
    assert (fleet["rul_lower"] <= fleet["rul_mean"]).all()
    assert (fleet["rul_mean"] <= fleet["rul_upper"]).all()
    ranks = fleet["risk"].map(RISK_ORDER.index)
    assert ranks.is_monotonic_increasing
    for _, group in fleet.groupby("risk"):
        assert group["rul_lower"].is_monotonic_increasing


def test_fleet_predictions_are_cached_until_refresh(platform):
    first = platform.fleet_predictions()
    first.loc[0, "rul_mean"] = -1.0  # callers get a copy
    assert platform.fleet_predictions().loc[0, "rul_mean"] != -1.0
    cached = platform._predictions
    assert platform.fleet_predictions() is not cached  # copy of the cache
    assert platform._predictions is cached
    platform.refresh()
    assert platform._predictions is None


def test_fleet_summary_counts_every_engine(platform):
    summary = platform.fleet_summary()
    assert summary["engines"] == N_UNITS
    assert sum(summary["risk_counts"].values()) == N_UNITS
    assert summary["model_version"].startswith("rul-fd001")
    assert summary["open_work_orders"] >= 1  # seeded backlog


def test_sync_creates_work_orders_and_is_idempotent(platform):
    fleet = platform.fleet_predictions()
    actionable = int((fleet["risk"] != "low").sum())
    assert actionable > 0

    first = platform.sync_work_orders()
    assert first["created"] == actionable
    assert len(first["created_numbers"]) == actionable

    second = platform.sync_work_orders()
    assert second["created"] == 0
    assert second["escalated"] == 0
    assert second["skipped_reasons"].get("duplicate", 0) == actionable

    predictive = platform.list_work_orders(active_only=True)
    ai_orders = [w for w in predictive if w["source"] == "ai"]
    assert len(ai_orders) == actionable
    assert all(w["predicted_rul"] is not None and w["due_date"] for w in ai_orders)


def test_schedule_respects_skills_and_segments_long_jobs(platform):
    platform.sync_work_orders()
    result = platform.build_schedule(horizon_days=14, time_limit_s=2, shift_hours=8.0)
    schedule, problem = result.schedule, result.problem
    assert schedule.assignments
    for assignment in schedule.assignments:
        job = problem.job(assignment.job_id)
        tech = problem.technician(assignment.technician_id)
        assert job.required_skill in tech.skills
        assert assignment.duration_hours <= 8.0 + 1e-9
    assert len(result.frame) == len(schedule.assignments)
    assert {"work_order", "title", "priority", "start", "finish"} <= set(result.frame.columns)
    assert (result.frame["start_hour"] >= 8.0).all()
    # 12 h predictive jobs are split into two segments of one shift each.
    assert any("#" in job.id for job in problem.jobs)
    placed_and_left = len(schedule.assignments) + len(schedule.unscheduled)
    assert placed_and_left == len(problem.jobs)
    assert set(result.utilisation["technician_id"]) == {t.id for t in problem.technicians}


def test_schedule_reports_missing_skill(platform):
    wo = platform.create_work_order(
        "ENG-001", "Weld repair of bypass duct", required_skill="welding", estimated_hours=4
    )
    result = platform.build_schedule(horizon_days=7, time_limit_s=1, method="greedy")
    reasons = dict(zip(result.unscheduled["work_order"], result.unscheduled["reason"], strict=True))
    assert reasons[wo["number"]] == UnscheduledReason.NO_QUALIFIED_TECHNICIAN.value


def test_schedule_delays_jobs_waiting_for_parts(platform):
    platform.sync_work_orders()
    orders = platform.list_work_orders(active_only=True)
    waiting = [
        w["number"]
        for w in orders
        if any(not p["reserved"] and not p["consumed"] for p in w["parts"])
    ]
    result = platform.build_schedule(horizon_days=14, time_limit_s=1, method="greedy")
    jobs = {j.id.split("#")[0]: j for j in result.problem.jobs}
    for number in waiting:
        assert jobs[number].parts_available_day > 0


def test_kpis_report_reliability_backlog_and_costs(platform):
    kpis = platform.kpis(window_days=365)
    assert kpis["window"]["days"] == 365
    assert kpis["reliability"]["failures"] >= 1
    assert 0 < kpis["reliability"]["availability"] <= 1
    active = platform.list_work_orders(active_only=True)
    assert kpis["backlog"]["total"] == len(active)
    assert kpis["costs"]["total_cost"] > 0
    assert kpis["planned"]["planned"] >= 1
    with pytest.raises(ValueError):
        platform.kpis(window_days=0)


def test_copilot_answers_offline_with_fleet_grounding(platform):
    platform.sync_work_orders()
    fleet = platform.fleet_predictions()
    copilot = platform.copilot()
    answer = copilot.ask("Which engines need attention first?")
    assert fleet["asset_code"].iloc[0] in answer.text

    code = fleet["asset_code"].iloc[0]
    about = copilot.ask(f"What is the status of {code}?")
    assert about.assets == [code]
    howto = copilot.ask("How do I perform a borescope inspection of the HPC?")
    assert howto.sources  # grounded in the maintenance manuals


def test_maintenance_economics_beats_run_to_failure(platform):
    code = platform.fleet_predictions()["asset_code"].iloc[0]
    econ = platform.maintenance_economics(code)
    assert econ["asset_code"] == code
    assert econ["optimal_cycles"] > 0
    assert 0 < econ["failure_probability"] < 0.5
    assert econ["optimal_days"] == pytest.approx(econ["optimal_cycles"] / 4.0)
    assert econ["savings_fraction"] > 0
    assert econ["predictive_cost_rate"] < econ["run_to_failure_cost_rate"]
    assert econ["recommended_date"] >= datetime(2027, 1, 1)
    assert len(econ["curve"]) == 40
    with pytest.raises(NotFoundError):
        platform.maintenance_economics("ENG-999")


def test_asset_detail_includes_history_factors_and_open_orders(platform, dirs):
    platform.sync_work_orders()
    code = platform.fleet_predictions()["asset_code"].iloc[0]
    detail = platform.asset_detail(code.lower())
    unit = detail["prediction"]["unit"]
    raw = load_split("FD001", "test", dirs[0])
    assert len(detail["history"]) == int((raw["unit"] == unit).sum())
    assert detail["asset"]["code"] == code
    assert detail["sensors"] and set(detail["sensors"]) <= set(detail["history"].columns)
    assert detail["open_work_orders"]
    assert isinstance(detail["top_factors"], list)
    with pytest.raises(NotFoundError):
        platform.asset_detail("ENG-404")


def test_work_order_lifecycle_through_platform(platform):
    wo = platform.create_work_order(
        "ENG-002", "Borescope HPC stage 5", required_skill="borescope", estimated_hours=3
    )
    techs = platform.list_technicians()
    unqualified = next(t for t in techs if "borescope" not in t["skills"])
    qualified = next(t for t in techs if "borescope" in t["skills"])

    with pytest.raises(AssignmentError):
        platform.assign_work_order(wo["number"], unqualified["id"])
    with pytest.raises(InvalidTransitionError):
        platform.start_work_order(wo["number"])
    with pytest.raises(NotFoundError):
        platform.assign_work_order(wo["number"], 9999)

    assert platform.assign_work_order(wo["number"], qualified["id"])["status"] == "assigned"
    assert platform.start_work_order(wo["number"])["status"] == "in_progress"
    done = platform.complete_work_order(wo["number"], 2.5, notes="No damage found")
    assert done["status"] == "completed"
    assert done["labour_cost"] == pytest.approx(2.5 * qualified["hourly_rate"])
    with pytest.raises(InvalidTransitionError):
        platform.cancel_work_order(wo["number"])
    with pytest.raises(NotFoundError):
        platform.get_work_order("WO-0000-00000")


def test_predict_history_validates_and_scores(platform, dirs):
    raw = load_split("FD001", "test", dirs[0])
    sample = raw[raw["unit"].isin([1, 2])]
    out = platform.predict_history(sample)
    assert list(out["unit"]) == [1, 2]
    assert {"rul_mean", "rul_lower", "rul_upper", "risk", "failure_mode"} <= set(out.columns)
    with pytest.raises(ValueError, match="missing columns"):
        platform.predict_history(sample.drop(columns=["s_3"]))
    with pytest.raises(ValueError):
        platform.predict_history(pd.DataFrame(columns=COLUMNS))


def test_drift_report_and_model_info(platform):
    report = platform.drift_report()
    assert isinstance(report, DriftReport)
    assert set(report.features.index) == set(platform.bundle.pipeline.sensors)
    assert platform.drift_report() is report  # cached
    info = platform.model_info()
    assert info["model"] == "linear"
    assert info["registry"] and info["registry"][0]["stage"] == "production"
    assert "rmse" in info["metrics"]


def test_from_settings_uses_environment(dirs, monkeypatch, tmp_path):
    from smart_maintenance.config import get_settings

    raw, models = dirs
    monkeypatch.setenv("SM_MODELS_DIR", str(models))
    monkeypatch.setenv("SM_DATABASE_URL", f"sqlite:///{(tmp_path / 'cmms.db').as_posix()}")
    # The raw split lives in ``<data_dir>/raw``; point data_dir at a folder that has it.
    data_dir = tmp_path / "data"
    (data_dir / "raw").mkdir(parents=True)
    for file in raw.iterdir():
        (data_dir / "raw" / file.name).write_bytes(file.read_bytes())
    monkeypatch.setenv("SM_DATA_DIR", str(data_dir))
    get_settings.cache_clear()
    try:
        first = MaintenancePlatform.from_settings("fd001", train_if_missing=False, now=NOW)
        assert len(first.list_assets()) == N_UNITS
        # A second start on the same database does not seed the plant again.
        second = MaintenancePlatform.from_settings("FD001", train_if_missing=False, now=NOW)
        assert len(second.list_assets()) == N_UNITS
    finally:
        get_settings.cache_clear()


def test_build_without_champion_can_refuse_to_train(dirs, tmp_path):
    with pytest.raises(FileNotFoundError):
        MaintenancePlatform.build(
            raw_dir=dirs[0],
            models_dir=tmp_path / "empty",
            database_url="sqlite://",
            train_if_missing=False,
        )
