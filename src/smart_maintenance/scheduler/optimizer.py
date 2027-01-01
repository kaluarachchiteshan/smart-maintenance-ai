"""Maintenance plan optimisation with CP-SAT and a greedy fallback.

Model
-----
For every job ``j`` and every *feasible slot* ``(technician k, day d)`` - the
technician holds the skill, works that day, the day is not a blackout, lies in
``[release_day, horizon)`` and offers at least ``duration`` hours - a boolean
``x[j, k, d]`` is created. Each job takes at most one slot; leaving it out
costs a penalty larger than any possible scheduling cost, so the solver only
drops jobs when capacity truly runs out.

Constraints:

* per technician-day, the sum of job durations does not exceed capacity;
* per asset-day, at most ``max_jobs_per_asset_per_day`` jobs are placed.

Objective (minimised)::

    sum  LATENESS_WEIGHT * priority * max(0, d - due_day)
       + START_WEIGHT    * (risk + priority / max_priority) * d / horizon
       + UNSCHEDULED_PENALTY * (1 + priority) * unscheduled

The start-day term pulls risky and important jobs towards the front of the
horizon so urgent work is never queued behind routine work.

The solver runs single-threaded with a fixed seed, so results are
deterministic for a given input. If OR-Tools is not installed, or it returns
no solution within the time limit, :func:`solve` falls back to
:func:`solve_greedy` (earliest-due-date first, then priority).
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from smart_maintenance.scheduler.model import (
    Assignment,
    Job,
    PlanningProblem,
    Schedule,
    SolverStatus,
    UnscheduledJob,
    UnscheduledReason,
    technician_utilisation,
    total_weighted_lateness,
)

__all__ = [
    "LATENESS_WEIGHT",
    "START_WEIGHT",
    "UNSCHEDULED_PENALTY",
    "Slot",
    "feasible_slots",
    "objective_value",
    "ortools_available",
    "solve",
    "solve_cpsat",
    "solve_greedy",
]

LATENESS_WEIGHT = 10.0
"""Cost of one priority-weighted day of lateness."""

START_WEIGHT = 1.0
"""Cost scale of starting a maximally risky/important job at the end of the horizon."""

UNSCHEDULED_PENALTY = 1_000_000.0
"""Base penalty for leaving a job out; multiplied by ``1 + priority``."""

_SCALE = 1000  # objective coefficients are scaled to integers for CP-SAT
_MINUTES = 60  # durations and capacities are modelled in whole minutes


@dataclass(frozen=True, slots=True)
class Slot:
    """A technician-day on which a given job could be performed."""

    technician_id: str
    day: int


def ortools_available() -> bool:
    """Whether the OR-Tools CP-SAT solver can be imported."""
    try:
        from ortools.sat.python import cp_model  # noqa: F401
    except ImportError:
        return False
    return True


def _minutes(hours: float) -> int:
    return round(hours * _MINUTES)


def feasible_slots(problem: PlanningProblem, job: Job) -> list[Slot]:
    """All technician-days satisfying the hard constraints of ``job`` in isolation."""
    slots: list[Slot] = []
    need = _minutes(job.duration_hours)
    for day in range(job.release_day, problem.horizon_days):
        if not problem.is_working_day(day):
            continue
        for tech in problem.technicians:
            if tech.can_do(job) and _minutes(tech.capacity_on(day)) >= need:
                slots.append(Slot(tech.id, day))
    return slots


def _diagnose(problem: PlanningProblem, job: Job) -> UnscheduledJob:
    """Explain why ``job`` has no feasible slot at all."""
    if not any(t.can_do(job) for t in problem.technicians):
        return UnscheduledJob(
            job.id,
            UnscheduledReason.NO_QUALIFIED_TECHNICIAN,
            f"no technician has skill '{job.required_skill}'",
        )
    if job.release_day >= problem.horizon_days:
        return UnscheduledJob(
            job.id,
            UnscheduledReason.RELEASED_AFTER_HORIZON,
            f"released on day {job.release_day} (earliest_day={job.earliest_day}, "
            f"parts_available_day={job.parts_available_day}), horizon is "
            f"{problem.horizon_days} days",
        )
    return UnscheduledJob(
        job.id,
        UnscheduledReason.NO_FEASIBLE_SLOT,
        f"no qualified technician has {job.duration_hours:g} h available on a working day "
        f"between day {job.release_day} and {problem.horizon_days - 1}",
    )


def _capacity_exhausted(job: Job) -> UnscheduledJob:
    return UnscheduledJob(
        job.id,
        UnscheduledReason.CAPACITY_EXHAUSTED,
        "feasible slots exist but technician or asset capacity was used by other jobs",
    )


def _max_priority(problem: PlanningProblem) -> float:
    return max((j.priority for j in problem.jobs), default=1.0) or 1.0


def _slot_cost(problem: PlanningProblem, job: Job, day: int, max_priority: float) -> float:
    urgency = job.risk + job.priority / max_priority
    return LATENESS_WEIGHT * job.priority * job.lateness(day) + START_WEIGHT * urgency * (
        day / problem.horizon_days
    )


def _unscheduled_cost(job: Job) -> float:
    return UNSCHEDULED_PENALTY * (1.0 + job.priority)


def objective_value(
    problem: PlanningProblem,
    assignments: Sequence[Assignment],
    unscheduled: Sequence[UnscheduledJob],
) -> float:
    """Evaluate the planning objective of a solution (lower is better).

    The same function scores CP-SAT and greedy solutions, so their values are
    directly comparable.
    """
    jobs = {j.id: j for j in problem.jobs}
    max_priority = _max_priority(problem)
    total = sum(_slot_cost(problem, jobs[a.job_id], a.day, max_priority) for a in assignments)
    total += sum(_unscheduled_cost(jobs[u.job_id]) for u in unscheduled)
    return total


def _sequence(
    problem: PlanningProblem, placed: Sequence[tuple[Job, str, int]]
) -> tuple[Assignment, ...]:
    """Turn (job, technician, day) triples into timed assignments.

    Within a technician-day, jobs are run back to back from the start of the
    shift, most urgent first.
    """
    buckets: dict[tuple[str, int], list[Job]] = defaultdict(list)
    for job, tech_id, day in placed:
        buckets[(tech_id, day)].append(job)
    out: list[Assignment] = []
    for (tech_id, day), jobs in sorted(buckets.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        clock = 0.0
        for job in sorted(jobs, key=lambda j: (-j.priority, -j.risk, j.id)):
            out.append(
                Assignment(
                    job_id=job.id,
                    asset_id=job.asset_id,
                    technician_id=tech_id,
                    day=day,
                    start_hour=clock,
                    end_hour=clock + job.duration_hours,
                )
            )
            clock += job.duration_hours
    return tuple(out)


def _build_schedule(
    problem: PlanningProblem,
    placed: Sequence[tuple[Job, str, int]],
    unscheduled: Sequence[UnscheduledJob],
    status: SolverStatus,
    solver: str,
    started: float,
) -> Schedule:
    assignments = _sequence(problem, placed)
    order = {j.id: i for i, j in enumerate(problem.jobs)}
    unscheduled_sorted = tuple(sorted(unscheduled, key=lambda u: order[u.job_id]))
    return Schedule(
        assignments=assignments,
        unscheduled=unscheduled_sorted,
        objective=objective_value(problem, assignments, unscheduled_sorted),
        status=status,
        solver=solver,
        utilisation=technician_utilisation(problem, assignments),
        total_weighted_lateness=total_weighted_lateness(problem, assignments),
        wall_time_s=time.perf_counter() - started,
    )


def solve_greedy(problem: PlanningProblem) -> Schedule:
    """Earliest-due-date heuristic.

    Jobs are taken in order of due day (no deadline last), then descending
    priority and risk. Each job goes to the earliest feasible day on the
    qualified technician with the most remaining hours that day. The result is
    always feasible but not necessarily optimal.
    """
    started = time.perf_counter()
    remaining: dict[tuple[str, int], int] = {
        (t.id, d): _minutes(t.capacity_on(d)) for t in problem.technicians for d in problem.days
    }
    asset_load: dict[tuple[str, int], int] = defaultdict(int)
    placed: list[tuple[Job, str, int]] = []
    unscheduled: list[UnscheduledJob] = []

    def key(job: Job) -> tuple[float, float, float, str]:
        due = math.inf if job.due_day is None else float(job.due_day)
        return (due, -job.priority, -job.risk, job.id)

    for job in sorted(problem.jobs, key=key):
        slots = feasible_slots(problem, job)
        if not slots:
            unscheduled.append(_diagnose(problem, job))
            continue
        need = _minutes(job.duration_hours)
        chosen: Slot | None = None
        for day in sorted({s.day for s in slots}):
            if asset_load[(job.asset_id, day)] >= problem.max_jobs_per_asset_per_day:
                continue
            candidates = [
                s for s in slots if s.day == day and remaining[(s.technician_id, day)] >= need
            ]
            if candidates:
                chosen = max(
                    candidates,
                    key=lambda s: (remaining[(s.technician_id, s.day)], s.technician_id),
                )
                break
        if chosen is None:
            unscheduled.append(_capacity_exhausted(job))
            continue
        remaining[(chosen.technician_id, chosen.day)] -= need
        asset_load[(job.asset_id, chosen.day)] += 1
        placed.append((job, chosen.technician_id, chosen.day))

    return _build_schedule(
        problem, placed, unscheduled, SolverStatus.HEURISTIC, "greedy-edf", started
    )


def solve_cpsat(problem: PlanningProblem, time_limit_s: float = 10.0, seed: int = 0) -> Schedule:
    """Solve ``problem`` with the OR-Tools CP-SAT solver.

    Args:
        problem: The planning problem.
        time_limit_s: Wall-clock limit for the search.
        seed: Random seed; together with a single worker this makes runs reproducible.

    Returns:
        The best schedule found. If the solver finds no solution within the
        limit, the greedy schedule is returned instead.

    Raises:
        ImportError: If OR-Tools is not installed.
    """
    from ortools.sat.python import cp_model

    started = time.perf_counter()
    model = cp_model.CpModel()
    max_priority = _max_priority(problem)

    x: dict[tuple[str, str, int], cp_model.IntVar] = {}
    slots_by_job: dict[str, list[Slot]] = {}
    unscheduled: list[UnscheduledJob] = []
    tech_day_terms: dict[tuple[str, int], list[tuple[int, cp_model.IntVar]]] = defaultdict(list)
    asset_day_terms: dict[tuple[str, int], list[cp_model.IntVar]] = defaultdict(list)
    objective_terms: list[tuple[int, cp_model.IntVar]] = []
    skip_vars: dict[str, cp_model.IntVar] = {}

    for job in problem.jobs:
        slots = feasible_slots(problem, job)
        if not slots:
            unscheduled.append(_diagnose(problem, job))
            continue
        slots_by_job[job.id] = slots
        need = _minutes(job.duration_hours)
        job_vars = []
        for slot in slots:
            var = model.new_bool_var(f"x[{job.id},{slot.technician_id},{slot.day}]")
            x[(job.id, slot.technician_id, slot.day)] = var
            job_vars.append(var)
            tech_day_terms[(slot.technician_id, slot.day)].append((need, var))
            asset_day_terms[(job.asset_id, slot.day)].append(var)
            cost = round(_slot_cost(problem, job, slot.day, max_priority) * _SCALE)
            if cost:
                objective_terms.append((cost, var))
        skip = model.new_bool_var(f"skip[{job.id}]")
        skip_vars[job.id] = skip
        model.add_exactly_one([*job_vars, skip])
        objective_terms.append((round(_unscheduled_cost(job) * _SCALE), skip))

    techs = {t.id: t for t in problem.technicians}
    for (tech_id, day), terms in tech_day_terms.items():
        capacity = _minutes(techs[tech_id].capacity_on(day))
        model.add(sum(c * v for c, v in terms) <= capacity)
    for terms in asset_day_terms.values():
        if len(terms) > problem.max_jobs_per_asset_per_day:
            model.add(sum(terms) <= problem.max_jobs_per_asset_per_day)

    model.minimize(sum(c * v for c, v in objective_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = seed
    code = solver.solve(model)

    if code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        fallback = solve_greedy(problem)
        status = SolverStatus.INFEASIBLE if code == cp_model.INFEASIBLE else fallback.status
        return Schedule(
            assignments=fallback.assignments,
            unscheduled=fallback.unscheduled,
            objective=fallback.objective,
            status=status,
            solver="greedy-edf (cp-sat returned no solution)",
            utilisation=fallback.utilisation,
            total_weighted_lateness=fallback.total_weighted_lateness,
            wall_time_s=time.perf_counter() - started,
        )

    jobs = {j.id: j for j in problem.jobs}
    placed: list[tuple[Job, str, int]] = []
    for job_id, slots in slots_by_job.items():
        if solver.boolean_value(skip_vars[job_id]):
            unscheduled.append(_capacity_exhausted(jobs[job_id]))
            continue
        for slot in slots:
            if solver.boolean_value(x[(job_id, slot.technician_id, slot.day)]):
                placed.append((jobs[job_id], slot.technician_id, slot.day))
                break

    status = SolverStatus.OPTIMAL if code == cp_model.OPTIMAL else SolverStatus.FEASIBLE
    return _build_schedule(problem, placed, unscheduled, status, "cp-sat", started)


def solve(
    problem: PlanningProblem,
    time_limit_s: float = 10.0,
    *,
    method: str = "auto",
    seed: int = 0,
) -> Schedule:
    """Build a maintenance plan.

    Args:
        problem: The planning problem.
        time_limit_s: Wall-clock limit for CP-SAT.
        method: ``"auto"`` (CP-SAT when available, else greedy), ``"cpsat"`` or ``"greedy"``.
        seed: Random seed passed to CP-SAT.

    Returns:
        The resulting :class:`~smart_maintenance.scheduler.model.Schedule`.
    """
    if time_limit_s <= 0:
        raise ValueError("time_limit_s must be positive")
    if method == "greedy":
        return solve_greedy(problem)
    if method == "cpsat":
        return solve_cpsat(problem, time_limit_s, seed)
    if method != "auto":
        raise ValueError(f"unknown method: {method!r}")
    if ortools_available():
        return solve_cpsat(problem, time_limit_s, seed)
    return solve_greedy(problem)
