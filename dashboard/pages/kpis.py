"""Reliability and maintenance KPIs."""

from __future__ import annotations

import components as ui
import streamlit as st

platform = ui.page_header("Maintenance KPIs", "MTBF, MTTR, availability, backlog and costs.")

window = st.segmented_control(
    "Window", [30, 90, 180, 365], default=365, format_func=lambda d: f"{d} days"
)
kpis = platform.kpis(int(window or 365))

tiles = ui.kpi_tiles(kpis)
for start in range(0, len(tiles), 4):
    for column, (label, value, help_text) in zip(
        st.columns(4), tiles[start : start + 4], strict=False
    ):
        column.metric(label, value, help=help_text)

left, right = st.columns(2)
with left:
    st.subheader("Backlog by priority")
    st.plotly_chart(ui.backlog_figure(kpis["backlog"]["by_priority"]), width="stretch")
with right:
    st.subheader("Cost by work type")
    st.plotly_chart(ui.cost_by_type_figure(kpis["costs"]["by_type"]), width="stretch")

c = kpis["costs"]
st.caption(
    f"{c['work_orders']} work orders completed between {kpis['window']['start']:%Y-%m-%d} and "
    f"{kpis['window']['end']:%Y-%m-%d}: labour {ui.fmt_money(c['labour_cost'])}, "
    f"parts {ui.fmt_money(c['parts_cost'])}. Planned {kpis['planned']['planned']}, "
    f"unplanned {kpis['planned']['unplanned']}."
)
