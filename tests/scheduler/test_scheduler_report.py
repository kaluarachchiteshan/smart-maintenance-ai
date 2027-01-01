from smart_maintenance.scheduler.model import (
    Assignment,
    Schedule,
    SolverStatus,
    UnscheduledJob,
    UnscheduledReason,
)
from smart_maintenance.scheduler.report import (
    ASSIGNMENT_COLUMNS,
    UNSCHEDULED_COLUMNS,
    schedule_to_frame,
    summarize,
    unscheduled_to_frame,
    utilisation_to_frame,
)


def _schedule(assignments=(), unscheduled=(), utilisation=None) -> Schedule:
    return Schedule(
        assignments=tuple(assignments),
        unscheduled=tuple(unscheduled),
        objective=12.5,
        status=SolverStatus.OPTIMAL,
        solver="cp-sat",
        utilisation=utilisation if utilisation is not None else {"T1": 0.5, "T2": 0.25},
        total_weighted_lateness=3.0,
        wall_time_s=0.1,
    )


SAMPLE = _schedule(
    assignments=[
        Assignment("J2", "A2", "T1", day=1, start_hour=0.0, end_hour=2.0),
        Assignment("J1", "A1", "T1", day=0, start_hour=2.0, end_hour=5.0),
        Assignment("J3", "A3", "T2", day=0, start_hour=0.0, end_hour=1.5),
    ],
    unscheduled=[UnscheduledJob("J9", UnscheduledReason.NO_QUALIFIED_TECHNICIAN, "no skill")],
)


def test_schedule_to_frame_is_sorted_and_shifted():
    frame = schedule_to_frame(SAMPLE, shift_start_hour=8.0)
    assert tuple(frame.columns) == ASSIGNMENT_COLUMNS
    assert list(frame["job_id"]) == ["J1", "J3", "J2"]
    first = frame.iloc[0]
    assert (first["start_hour"], first["end_hour"], first["duration_hours"]) == (10.0, 13.0, 3.0)


def test_empty_schedule_frames():
    empty = _schedule(utilisation={})
    frame = schedule_to_frame(empty)
    assert frame.empty and tuple(frame.columns) == ASSIGNMENT_COLUMNS
    assert unscheduled_to_frame(empty).empty
    assert utilisation_to_frame(empty).empty
    assert "Scheduled 0 of 0 jobs" in summarize(empty)


def test_unscheduled_and_utilisation_frames():
    unscheduled = unscheduled_to_frame(SAMPLE)
    assert tuple(unscheduled.columns) == UNSCHEDULED_COLUMNS
    assert unscheduled.iloc[0].to_dict() == {
        "job_id": "J9",
        "reason": "no_qualified_technician",
        "detail": "no skill",
    }
    load = utilisation_to_frame(SAMPLE).set_index("technician_id")
    assert load.loc["T1", "jobs"] == 2
    assert load.loc["T2", "utilisation"] == 0.25


def test_summary_mentions_key_figures():
    text = summarize(SAMPLE)
    assert "cp-sat (optimal)" in text
    assert "Scheduled 3 of 4 jobs" in text
    assert "highest T1 at 50%" in text
    assert "J9: no_qualified_technician" in text
