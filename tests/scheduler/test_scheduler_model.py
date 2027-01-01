import pytest

from smart_maintenance.scheduler.model import (
    Assignment,
    Job,
    PlanningProblem,
    Technician,
    technician_utilisation,
    total_weighted_lateness,
)


def _job(job_id: str = "J1", **kwargs) -> Job:
    defaults = {"asset_id": "A1", "duration_hours": 2.0, "required_skill": "mech"}
    defaults.update(kwargs)
    return Job(id=job_id, **defaults)


def test_job_release_day_and_lateness():
    job = _job(earliest_day=1, parts_available_day=3, due_day=4)
    assert job.release_day == 3
    assert job.lateness(2) == 0
    assert job.lateness(6) == 2
    assert _job(due_day=None).lateness(100) == 0


@pytest.mark.parametrize(
    "kwargs",
    [{"duration_hours": 0.0}, {"risk": 1.5}, {"priority": -1.0}, {"earliest_day": -1}],
)
def test_job_validation(kwargs):
    with pytest.raises(ValueError):
        _job(**kwargs)


def test_technician_capacity():
    tech = Technician(
        "T1", {"mech"}, capacity_hours=8.0, hours_per_day={2: 4.0}, unavailable_days={3}
    )
    assert isinstance(tech.skills, frozenset)
    assert tech.capacity_on(0) == 8.0
    assert tech.capacity_on(2) == 4.0
    assert tech.capacity_on(3) == 0.0
    assert tech.can_do(_job())
    assert not tech.can_do(_job(required_skill="elec"))
    hash(tech)


def test_problem_validation_and_lookup():
    tech = Technician("T1", {"mech"})
    problem = PlanningProblem(jobs=[_job()], technicians=[tech], horizon_days=5, blackout_days={2})
    assert problem.job("J1").id == "J1"
    assert problem.technician("T1") is tech
    assert problem.is_working_day(1)
    assert not problem.is_working_day(2)
    assert not problem.is_working_day(5)
    with pytest.raises(KeyError):
        problem.job("missing")
    with pytest.raises(ValueError, match="duplicate job"):
        PlanningProblem(jobs=[_job(), _job()], technicians=[tech], horizon_days=5)
    with pytest.raises(ValueError):
        PlanningProblem(jobs=[], technicians=[tech], horizon_days=0)


def test_kpi_helpers():
    tech = Technician("T1", {"mech"}, capacity_hours=8.0)
    jobs = [_job("J1", due_day=0, priority=3.0), _job("J2", due_day=5)]
    problem = PlanningProblem(jobs=jobs, technicians=[tech], horizon_days=2, blackout_days={1})
    assignments = [
        Assignment("J1", "A1", "T1", day=0, start_hour=0.0, end_hour=2.0),
        Assignment("J2", "A1", "T1", day=0, start_hour=2.0, end_hour=4.0),
    ]
    assert technician_utilisation(problem, assignments) == {"T1": pytest.approx(0.5)}
    assert total_weighted_lateness(problem, assignments) == 0.0
    late = [Assignment("J1", "A1", "T1", day=2, start_hour=0.0, end_hour=2.0)]
    assert total_weighted_lateness(problem, late) == 6.0
