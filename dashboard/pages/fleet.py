"""Fleet overview: risk tiles, RUL intervals sorted by risk and the fleet table."""

from __future__ import annotations

import components as ui
import streamlit as st

platform = ui.page_header(
    "Fleet overview",
    "Remaining useful life (RUL) with 90% conformal intervals; risk follows the lower bound.",
)
fleet = platform.fleet_predictions()
summary = platform.fleet_summary()
counts = ui.risk_counts(fleet)

# Two rows of four keep labels readable on laptop-width screens.
for column, level in zip(st.columns(4), ui.RISK_ORDER, strict=True):
    column.metric(ui.risk_label(level), counts[level], help=f"Engines at {level} risk")
fleet_tiles = st.columns(4)
fleet_tiles[0].metric("Engines", summary["engines"])
fleet_tiles[1].metric("Mean RUL", ui.fmt_number(summary["mean_rul"], 0, " cyc"))
fleet_tiles[2].metric(
    "Lowest RUL bound",
    ui.fmt_number(summary["min_rul_lower"], 0, " cyc"),
    help="Smallest 90% lower bound in the fleet",
)
fleet_tiles[3].metric("Open work orders", summary["open_work_orders"])

left, right = st.columns([3, 1])
with left:
    st.subheader("RUL by engine, most urgent first")
    shown = len(fleet)
    if len(fleet) > 10:
        shown = st.slider("Engines shown", 10, len(fleet), min(40, len(fleet)))
    st.plotly_chart(ui.rul_interval_figure(fleet, shown), width="stretch")
with right:
    st.subheader("Risk mix")
    st.plotly_chart(ui.risk_bar_figure(counts), width="stretch")
    st.markdown(" ".join(ui.risk_chip(level) for level in ui.RISK_ORDER), unsafe_allow_html=True)
    st.caption("critical <= 20, high <= 50, medium <= 100 cycles (lower bound)")

st.subheader("Fleet table")
selected = st.multiselect(
    "Risk filter", list(ui.RISK_ORDER), default=list(ui.RISK_ORDER), format_func=ui.risk_label
)
table = ui.fleet_table(fleet[fleet["risk"].isin(selected)])
st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    column_config={
        "RUL": st.column_config.NumberColumn(format="%d"),
        "RUL lower": st.column_config.NumberColumn(format="%d"),
        "RUL upper": st.column_config.NumberColumn(format="%d"),
    },
)

codes = list(table["Asset"])
if codes:
    pick_col, button_col = st.columns([3, 1])
    choice = pick_col.selectbox("Engine", codes, key="fleet_pick")
    if button_col.button("Open engine detail", width="stretch"):
        st.session_state["selected_asset"] = choice
        st.switch_page("pages/engine.py")
