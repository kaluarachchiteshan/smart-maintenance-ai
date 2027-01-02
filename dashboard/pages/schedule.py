"""Optimised technician schedule: Gantt, utilisation and unscheduled reasons."""

from __future__ import annotations

import components as ui
import streamlit as st

platform = ui.page_header(
    "Maintenance schedule",
    "Open and assigned predictive and corrective work, placed by skill, parts and due date.",
)

c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
horizon = c1.slider("Horizon (days)", 3, 30, 14)
time_limit = c2.slider("Solver time limit (s)", 1, 30, 5)
method = c3.selectbox("Solver", ["auto", "cpsat", "greedy"], help="auto uses CP-SAT if installed")
c4.write("")
if c4.button("Plan", type="primary", width="stretch") or "schedule" not in st.session_state:
    with st.spinner("Optimising..."):
        st.session_state["schedule"] = platform.build_schedule(
            horizon, float(time_limit), method=method
        )
result = st.session_state["schedule"]
schedule = result.schedule

jobs_total = len(schedule.assignments) + len(schedule.unscheduled)
m = st.columns(5)
m[0].metric("Scheduled", f"{len(schedule.assignments)} / {jobs_total}")
m[1].metric("Unscheduled", len(schedule.unscheduled))
m[2].metric("Weighted lateness", f"{schedule.total_weighted_lateness:g}")
mean_util = (
    sum(schedule.utilisation.values()) / len(schedule.utilisation) if schedule.utilisation else 0
)
m[3].metric("Mean utilisation", ui.fmt_pct(mean_util, 0))
m[4].metric("Solver", f"{schedule.solver}", schedule.status.value, delta_color="off")

st.subheader("Technician Gantt")
if result.frame.empty:
    st.info("Nothing to schedule. Sync work orders from predictions first.")
else:
    st.plotly_chart(ui.gantt_figure(result.frame), width="stretch")

left, right = st.columns(2)
with left:
    st.subheader("Utilisation")
    st.plotly_chart(ui.utilisation_figure(result.utilisation), width="stretch")
with right:
    st.subheader("Unscheduled work")
    if result.unscheduled.empty:
        st.success("Every job fits in the horizon.")
    else:
        table = result.unscheduled.assign(
            priority=result.unscheduled["priority"].map(ui.risk_label),
            reason=result.unscheduled["reason"].map(ui.humanize),
        )[["job_id", "asset_code", "priority", "reason", "detail"]]
        st.dataframe(table, hide_index=True, width="stretch")

with st.expander("Planned jobs"):
    if not result.frame.empty:
        cols = ["job_id", "asset_id", "technician_id", "start", "finish", "priority", "title"]
        st.dataframe(result.frame[cols], hide_index=True, width="stretch")
    st.code(result.summary, language=None)
