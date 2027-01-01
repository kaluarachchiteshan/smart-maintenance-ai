"""Plain data model of a maintenance planning problem and its solution.

The planner works on a discrete horizon of days ``0 .. horizon_days - 1``.
Each :class:`Job` is placed on exactly one technician-day or reported as
unscheduled with a :class:`UnscheduledReason`. Objects are immutable
dataclasses so they can be built from any persistence layer through a thin
adapter and compared or hashed safely in tests.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

__all__ = [
    "Assignment",
    "Job",
    "PlanningProblem",
    "Schedule",
    "SolverStatus",
    "Technician",
    "UnscheduledJob",
    "UnscheduledReason",
    "technician_utilisation",
    "total_weighted_lateness",
]


@dataclass(frozen=True, slots=True)
class Job:
    """A maintenance work order to be placed in the plan.

    Attributes:
        id: Unique job identifier.
        asset_id: Asset (e.g. engine unit) the job is performed on.
        duration_hours: Labour hours; the job is done by one technician within one day.
        required_skill: Skill a technician must hold to perform the job.
        priority: Weight of the job in the objective (higher is more important).
        earliest_day: First day the job may start (inclusive).
        due_day: Day by which the job should be done, typically derived from the
            predicted RUL. ``None`` means no deadline.
        risk: Failure risk score in ``[0, 1]``; higher values pull the job earlier.
        parts_available_day: First day the required spare parts are on site.
    """

    id: str
    asset_id: str
    duration_hours: float
    required_skill: str
    priority: float = 1.0
    earliest_day: int = 0
    due_day: int | None = None
    risk: float = 0.0
    parts_available_day: int = 0

    def __post_init__(self) -> None:
        if self.duration_hours <= 0:
            raise ValueError(f"job {self.id}: duration_hours must be positive")
        if self.priority < 0:
            raise ValueError(f"job {self.id}: priority must be non-negative")
        if not 0.0 <= self.risk <= 1.0:
            raise ValueError(f"job {self.id}: risk must lie in [0, 1]")
        if self.earliest_day < 0 or self.parts_available_day < 0:
            raise ValueError(f"job {self.id}: day indices must be non-negative")

    @property
    def release_day(self) -> int:
        """First day the job can actually start (earliest day and parts on site)."""
        return max(self.earliest_day, self.parts_available_day)

    def lateness(self, day: int) -> int:
        """Days past ``due_day`` if started on ``day`` (0 when on time or no deadline)."""
        if self.due_day is None:
            return 0
        return max(0, day - self.due_day)


@dataclass(frozen=True, slots=True)
class Technician:
    """A maintenance technician and their availability.

    Attributes:
        id: Unique technician identifier.
        skills: Skills held by the technician.
        capacity_hours: Default working hours per day.
        hours_per_day: Optional per-day override of ``capacity_hours``.
        unavailable_days: Days on which the technician cannot work.
    """

    id: str
    skills: frozenset[str]
    capacity_hours: float = 8.0
    hours_per_day: Mapping[int, float] = field(default_factory=dict, hash=False)
    unavailable_days: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        # Accept any iterable for convenience; normalise to immutable containers.
        object.__setattr__(self, "skills", frozenset(self.skills))
        object.__setattr__(self, "unavailable_days", frozenset(self.unavailable_days))
        object.__setattr__(self, "hours_per_day", dict(self.hours_per_day))
        if self.capacity_hours < 0 or any(h < 0 for h in self.hours_per_day.values()):
            raise ValueError(f"technician {self.id}: capacity must be non-negative")

    def capacity_on(self, day: int) -> float:
        """Hours available on ``day`` (0 when unavailable)."""
        if day in self.unavailable_days:
            return 0.0
        return float(self.hours_per_day.get(day, self.capacity_hours))

    def can_do(self, job: Job) -> bool:
        """Whether the technician holds the skill required by ``job``."""
        return job.required_skill in self.skills


@dataclass(frozen=True, slots=True)
class PlanningProblem:
    """Everything the optimiser needs to build a plan.

    Attributes:
        jobs: Jobs to place.
        technicians: Available workforce.
        horizon_days: Number of planning days, ``0 .. horizon_days - 1``.
        blackout_days: Production-critical days on which no maintenance may happen.
        max_jobs_per_asset_per_day: Limit of concurrent interventions on one asset per day.
    """

    jobs: tuple[Job, ...]
    technicians: tuple[Technician, ...]
    horizon_days: int
    blackout_days: frozenset[int] = frozenset()
    max_jobs_per_asset_per_day: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "jobs", tuple(self.jobs))
        object.__setattr__(self, "technicians", tuple(self.technicians))
        object.__setattr__(self, "blackout_days", frozenset(self.blackout_days))
        if self.horizon_days <= 0:
            raise ValueError("horizon_days must be positive")
        if self.max_jobs_per_asset_per_day <= 0:
            raise ValueError("max_jobs_per_asset_per_day must be positive")
        _require_unique((j.id for j in self.jobs), "job")
        _require_unique((t.id for t in self.technicians), "technician")

    @property
    def days(self) -> range:
        """All day indices of the horizon."""
        return range(self.horizon_days)

    def job(self, job_id: str) -> Job:
        """Look up a job by id."""
        for job in self.jobs:
            if job.id == job_id:
                return job
        raise KeyError(job_id)

    def technician(self, technician_id: str) -> Technician:
        """Look up a technician by id."""
        for tech in self.technicians:
            if tech.id == technician_id:
                return tech
        raise KeyError(technician_id)

    def is_working_day(self, day: int) -> bool:
        """Whether maintenance may happen on ``day``."""
        return 0 <= day < self.horizon_days and day not in self.blackout_days


def _require_unique(ids: Iterable[str], kind: str) -> None:
    seen: set[str] = set()
    for item in ids:
        if item in seen:
            raise ValueError(f"duplicate {kind} id: {item}")
        seen.add(item)


@dataclass(frozen=True, slots=True)
class Assignment:
    """A job placed on a technician-day.

    ``start_hour`` and ``end_hour`` are offsets from the start of the shift.
    """

    job_id: str
    asset_id: str
    technician_id: str
    day: int
    start_hour: float
    end_hour: float

    @property
    def duration_hours(self) -> float:
        """Planned labour hours."""
        return self.end_hour - self.start_hour


class UnscheduledReason(StrEnum):
    """Why a job could not be placed in the plan."""

    NO_QUALIFIED_TECHNICIAN = "no_qualified_technician"
    """No technician holds the required skill."""

    RELEASED_AFTER_HORIZON = "released_after_horizon"
    """Earliest day or parts availability falls beyond the horizon."""

    NO_FEASIBLE_SLOT = "no_feasible_slot"
    """No working technician-day within the window has enough hours for the job."""

    CAPACITY_EXHAUSTED = "capacity_exhausted"
    """Feasible slots exist but were used by more valuable jobs."""


@dataclass(frozen=True, slots=True)
class UnscheduledJob:
    """A job left out of the plan, with a machine-readable reason and detail text."""

    job_id: str
    reason: UnscheduledReason
    detail: str = ""


class SolverStatus(StrEnum):
    """Outcome of an optimisation run."""

    OPTIMAL = "optimal"
    FEASIBLE = "feasible"
    HEURISTIC = "heuristic"
    INFEASIBLE = "infeasible"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Schedule:
    """Result of planning.

    Attributes:
        assignments: Placed jobs, ordered by day, technician and start hour.
        unscheduled: Jobs that were not placed.
        objective: Objective value (lower is better), comparable across solvers.
        status: Solver outcome.
        solver: Name of the method that produced the schedule.
        utilisation: Planned hours divided by available hours, per technician.
        total_weighted_lateness: Sum of ``priority * lateness`` over placed jobs.
        wall_time_s: Time spent solving.
    """

    assignments: tuple[Assignment, ...]
    unscheduled: tuple[UnscheduledJob, ...]
    objective: float
    status: SolverStatus
    solver: str
    utilisation: Mapping[str, float] = field(hash=False)
    total_weighted_lateness: float
    wall_time_s: float = 0.0

    @property
    def scheduled_job_ids(self) -> frozenset[str]:
        """Ids of all placed jobs."""
        return frozenset(a.job_id for a in self.assignments)

    def assignment_for(self, job_id: str) -> Assignment | None:
        """The assignment of ``job_id``, or ``None`` if it was not placed."""
        for assignment in self.assignments:
            if assignment.job_id == job_id:
                return assignment
        return None


def technician_utilisation(
    problem: PlanningProblem, assignments: Iterable[Assignment]
) -> dict[str, float]:
    """Planned hours over available hours (excluding blackout days) per technician."""
    planned: dict[str, float] = {t.id: 0.0 for t in problem.technicians}
    for assignment in assignments:
        planned[assignment.technician_id] += assignment.duration_hours
    result: dict[str, float] = {}
    for tech in problem.technicians:
        available = sum(tech.capacity_on(d) for d in problem.days if problem.is_working_day(d))
        result[tech.id] = planned[tech.id] / available if available > 0 else 0.0
    return result


def total_weighted_lateness(problem: PlanningProblem, assignments: Iterable[Assignment]) -> float:
    """Sum of ``priority * days late`` over the given assignments."""
    jobs = {j.id: j for j in problem.jobs}
    return float(sum(jobs[a.job_id].priority * jobs[a.job_id].lateness(a.day) for a in assignments))
