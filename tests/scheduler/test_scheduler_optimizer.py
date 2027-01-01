from collections import defaultdict

import pytest

from smart_maintenance.scheduler import optimizer
from smart_maintenance.scheduler.model import (
    Job,
    PlanningProblem,
    Schedule,
    SolverStatus,
    Technician,
    UnscheduledReason,
)
from smart_maintenance.scheduler.optimizer import (
    feasible_slots,
    objective_value,
    solve,
    solve_greedy,
)

requires_ortools = pytest.mark.skipif(
    not optimizer.ortools_available(), reason="OR-Tools not installed"
)

METHODS = [pytest.param("cpsat", marks=requires_ortools), "greedy"]


def assert_valid(problem: PlanningProblem, schedule: Schedule) -> None:
    """Check every hard constraint of the planning problem."""
    jobs = {j.id: j for j in problem.jobs}
    techs = {t.id: t for t in problem.technicians}
    placed = [a.job_id for a in schedule.assignments]
    skipped = [u.job_id for u in schedule.unscheduled]
    assert sorted(placed + skipped) == sorted(jobs), "every job appears exactly once"

    hours: dict[tuple[str, int], float] = defaultdict(float)
    per_asset: dict[tuple[str, int], int] = defaultdict(int)
    for a in schedule.assignments:
        job, tech = jobs[a.job_id], techs[a.technician_id]
        assert tech.can_do(job), f"{a.job_id} assigned to unqualified {a.technician_id}"
        assert problem.is_working_day(a.day), f"{a.job_id} on blackout/out-of-horizon day"
        assert a.day >= job.release_day
        assert a.day not in tech.unavailable_days
        assert a.duration_hours == pytest.approx(job.duration_hours)
        assert a.end_hour <= tech.capacity_on(a.day) + 1e-9
        hours[(a.technician_id, a.day)] += a.duration_hours
        per_asset[(a.asset_id, a.day)] += 1
    for (tech_id, day), used in hours.items():
        assert used <= techs[tech_id].capacity_on(day) + 1e-9
    assert all(n <= problem.max_jobs_per_asset_per_day for n in per_asset.values())


def _fleet_problem() -> PlanningProblem:
    techs = [
        Technician("T-mech", {"mech"}, capacity_hours=8.0, unavailable_days={1}),
        Technician("T-elec", {"elec"}, capacity_hours=6.0),
        Technician("T-both", {"mech", "elec"}, capacity_hours=8.0, hours_per_day={0: 4.0}),
    ]
    jobs = [
        Job(
            f"J{i}",
            f"E{i % 4}",
            2.0 + (i % 3),
            "mech" if i % 2 else "elec",
            priority=1.0 + (i % 4),
            due_day=1 + i % 5,
            risk=(i % 5) / 5,
            parts_available_day=i % 3,
        )
        for i in range(12)
    ]
    return PlanningProblem(jobs, techs, horizon_days=6, blackout_days={3})


@pytest.mark.parametrize("method", METHODS)
def test_fleet_schedule_respects_all_constraints(method):
    problem = _fleet_problem()
    schedule = solve(problem, time_limit_s=5, method=method)
    assert_valid(problem, schedule)
    assert schedule.assignments
    assert set(schedule.utilisation) == {t.id for t in problem.technicians}
    assert all(0.0 <= u <= 1.0 for u in schedule.utilisation.values())


@pytest.mark.parametrize("method", METHODS)
def test_capacity_respected(method):
    tech = Technician("T1", {"mech"}, capacity_hours=8.0)
    jobs = [Job(f"J{i}", f"A{i}", 3.0, "mech", due_day=0) for i in range(5)]
    problem = PlanningProblem(jobs, [tech], horizon_days=2)
    schedule = solve(problem, method=method)
    assert_valid(problem, schedule)
    # 2 jobs of 3 h fit per 8 h day -> 4 jobs over 2 days, one left out.
    assert len(schedule.assignments) == 4
    assert [u.reason for u in schedule.unscheduled] == [UnscheduledReason.CAPACITY_EXHAUSTED]


@pytest.mark.parametrize("method", METHODS)
def test_skills_respected(method):
    techs = [Technician("M", {"mech"}), Technician("E", {"elec"})]
    jobs = [Job("JM", "A1", 2.0, "mech"), Job("JE", "A2", 2.0, "elec")]
    problem = PlanningProblem(jobs, techs, horizon_days=1)
    schedule = solve(problem, method=method)
    assert_valid(problem, schedule)
    assert schedule.assignment_for("JM").technician_id == "M"
    assert schedule.assignment_for("JE").technician_id == "E"


@pytest.mark.parametrize("method", METHODS)
def test_blackout_and_unavailability_respected(method):
    tech = Technician("T1", {"mech"}, unavailable_days={1})
    job = Job("J1", "A1", 2.0, "mech", due_day=0)
    problem = PlanningProblem([job], [tech], horizon_days=4, blackout_days={0, 2})
    schedule = solve(problem, method=method)
    assert_valid(problem, schedule)
    assert schedule.assignment_for("J1").day == 3


@pytest.mark.parametrize("method", METHODS)
def test_parts_and_earliest_day_respected(method):
    tech = Technician("T1", {"mech"})
    jobs = [
        Job("parts", "A1", 2.0, "mech", parts_available_day=2, due_day=0),
        Job("window", "A2", 2.0, "mech", earliest_day=3, due_day=0),
    ]
    problem = PlanningProblem(jobs, [tech], horizon_days=5)
    schedule = solve(problem, method=method)
    assert schedule.assignment_for("parts").day == 2
    assert schedule.assignment_for("window").day == 3


@pytest.mark.parametrize("method", METHODS)
def test_asset_daily_limit(method):
    techs = [Technician("T1", {"mech"}), Technician("T2", {"mech"})]
    jobs = [Job(f"J{i}", "A1", 1.0, "mech", due_day=0) for i in range(3)]
    problem = PlanningProblem(jobs, techs, horizon_days=3, max_jobs_per_asset_per_day=1)
    schedule = solve(problem, method=method)
    assert_valid(problem, schedule)
    assert sorted(a.day for a in schedule.assignments) == [0, 1, 2]


@pytest.mark.parametrize("method", METHODS)
def test_urgent_job_scheduled_before_low_priority(method):
    tech = Technician("T1", {"mech"}, capacity_hours=4.0)
    jobs = [
        Job("routine", "A1", 4.0, "mech", priority=1.0, due_day=5, risk=0.1),
        Job("urgent", "A2", 4.0, "mech", priority=5.0, due_day=0, risk=0.95),
    ]
    problem = PlanningProblem(jobs, [tech], horizon_days=3)
    schedule = solve(problem, method=method)
    assert schedule.assignment_for("urgent").day == 0
    assert schedule.assignment_for("routine").day > 0
    assert schedule.total_weighted_lateness == 0.0


@requires_ortools
def test_cpsat_prefers_high_priority_when_capacity_is_short():
    tech = Technician("T1", {"mech"}, capacity_hours=4.0)
    jobs = [
        Job("low", "A1", 4.0, "mech", priority=1.0, due_day=0),
        Job("high", "A2", 4.0, "mech", priority=9.0, due_day=0),
    ]
    problem = PlanningProblem(jobs, [tech], horizon_days=1)
    schedule = solve(problem, method="cpsat")
    assert schedule.scheduled_job_ids == {"high"}
    assert schedule.unscheduled[0].job_id == "low"


@pytest.mark.parametrize("method", METHODS)
def test_infeasible_jobs_reported_with_reason(method):
    tech = Technician("T1", {"mech"}, capacity_hours=8.0)
    jobs = [
        Job("no-skill", "A1", 2.0, "hydraulics"),
        Job("too-long", "A2", 12.0, "mech"),
        Job("late-parts", "A3", 2.0, "mech", parts_available_day=10),
        Job("ok", "A4", 2.0, "mech"),
    ]
    problem = PlanningProblem(jobs, [tech], horizon_days=3)
    schedule = solve(problem, method=method)
    assert_valid(problem, schedule)
    reasons = {u.job_id: u.reason for u in schedule.unscheduled}
    assert reasons == {
        "no-skill": UnscheduledReason.NO_QUALIFIED_TECHNICIAN,
        "too-long": UnscheduledReason.NO_FEASIBLE_SLOT,
        "late-parts": UnscheduledReason.RELEASED_AFTER_HORIZON,
    }
    assert all(u.detail for u in schedule.unscheduled)
    assert schedule.scheduled_job_ids == {"ok"}


@requires_ortools
def test_cpsat_is_optimal_deterministic_and_not_worse_than_greedy():
    problem = _fleet_problem()
    first = solve(problem, time_limit_s=5, method="cpsat")
    second = solve(problem, time_limit_s=5, method="cpsat")
    greedy = solve_greedy(problem)
    assert first.status is SolverStatus.OPTIMAL
    assert first.assignments == second.assignments
    assert first.objective <= greedy.objective + 1e-6
    assert first.objective == pytest.approx(
        objective_value(problem, first.assignments, first.unscheduled)
    )


def test_greedy_status_and_sequencing():
    tech = Technician("T1", {"mech"}, capacity_hours=8.0)
    jobs = [Job("a", "A1", 3.0, "mech", priority=1.0), Job("b", "A2", 2.0, "mech", priority=2.0)]
    schedule = solve_greedy(PlanningProblem(jobs, [tech], horizon_days=1))
    assert schedule.status is SolverStatus.HEURISTIC
    b, a = schedule.assignments
    assert (b.job_id, b.start_hour, b.end_hour) == ("b", 0.0, 2.0)
    assert (a.job_id, a.start_hour, a.end_hour) == ("a", 2.0, 5.0)


def test_auto_falls_back_to_greedy_without_ortools(monkeypatch):
    monkeypatch.setattr(optimizer, "ortools_available", lambda: False)
    problem = _fleet_problem()
    schedule = solve(problem)
    assert schedule.solver == "greedy-edf"
    assert_valid(problem, schedule)


def test_feasible_slots_and_argument_validation():
    tech = Technician("T1", {"mech"}, unavailable_days={0})
    job = Job("J", "A", 2.0, "mech")
    problem = PlanningProblem([job], [tech], horizon_days=3, blackout_days={1})
    assert [(s.technician_id, s.day) for s in feasible_slots(problem, job)] == [("T1", 2)]
    with pytest.raises(ValueError):
        solve(problem, method="simplex")
    with pytest.raises(ValueError):
        solve(problem, time_limit_s=0)
