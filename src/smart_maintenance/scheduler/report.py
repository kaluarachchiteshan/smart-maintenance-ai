"""Tabular and text views of a maintenance schedule.

The frames produced here are Gantt-friendly (one row per job with day and
hour bounds) and can be fed straight into a dashboard or exported to CSV.
"""

from __future__ import annotations

import pandas as pd

from smart_maintenance.scheduler.model import Schedule

__all__ = [
    "ASSIGNMENT_COLUMNS",
    "UNSCHEDULED_COLUMNS",
    "schedule_to_frame",
    "summarize",
    "unscheduled_to_frame",
    "utilisation_to_frame",
]

ASSIGNMENT_COLUMNS = (
    "job_id",
    "asset_id",
    "technician_id",
    "day",
    "start_hour",
    "end_hour",
    "duration_hours",
)
UNSCHEDULED_COLUMNS = ("job_id", "reason", "detail")


def schedule_to_frame(schedule: Schedule, shift_start_hour: float = 0.0) -> pd.DataFrame:
    """One row per assignment, sorted by day, technician and start hour.

    Args:
        schedule: The schedule to tabulate.
        shift_start_hour: Clock hour at which shifts begin; added to the
            start and end offsets (e.g. ``8.0`` for an 08:00 shift).
    """
    rows = [
        {
            "job_id": a.job_id,
            "asset_id": a.asset_id,
            "technician_id": a.technician_id,
            "day": a.day,
            "start_hour": a.start_hour + shift_start_hour,
            "end_hour": a.end_hour + shift_start_hour,
            "duration_hours": a.duration_hours,
        }
        for a in schedule.assignments
    ]
    frame = pd.DataFrame(rows, columns=list(ASSIGNMENT_COLUMNS))
    if frame.empty:
        return frame.astype({"day": "int64", "start_hour": "float64", "end_hour": "float64"})
    return frame.sort_values(["day", "technician_id", "start_hour"], ignore_index=True)


def unscheduled_to_frame(schedule: Schedule) -> pd.DataFrame:
    """One row per job left out of the plan, with its reason."""
    rows = [
        {"job_id": u.job_id, "reason": u.reason.value, "detail": u.detail}
        for u in schedule.unscheduled
    ]
    return pd.DataFrame(rows, columns=list(UNSCHEDULED_COLUMNS))


def utilisation_to_frame(schedule: Schedule) -> pd.DataFrame:
    """Per-technician utilisation and number of assigned jobs."""
    counts: dict[str, int] = {}
    for assignment in schedule.assignments:
        counts[assignment.technician_id] = counts.get(assignment.technician_id, 0) + 1
    rows = [
        {"technician_id": tech_id, "utilisation": value, "jobs": counts.get(tech_id, 0)}
        for tech_id, value in schedule.utilisation.items()
    ]
    return pd.DataFrame(rows, columns=["technician_id", "utilisation", "jobs"])


def summarize(schedule: Schedule) -> str:
    """Short human-readable summary of a schedule."""
    total = len(schedule.assignments) + len(schedule.unscheduled)
    lines = [
        f"Solver: {schedule.solver} ({schedule.status.value}) in {schedule.wall_time_s:.2f} s",
        f"Scheduled {len(schedule.assignments)} of {total} jobs; "
        f"objective {schedule.objective:,.2f}; "
        f"weighted lateness {schedule.total_weighted_lateness:g}",
    ]
    if schedule.utilisation:
        mean = sum(schedule.utilisation.values()) / len(schedule.utilisation)
        busiest = max(schedule.utilisation.items(), key=lambda kv: (kv[1], kv[0]))
        lines.append(f"Utilisation: mean {mean:.0%}, highest {busiest[0]} at {busiest[1]:.0%}")
    if schedule.unscheduled:
        lines.append("Unscheduled:")
        lines.extend(f"  - {u.job_id}: {u.reason.value}" for u in schedule.unscheduled)
    return "\n".join(lines)
