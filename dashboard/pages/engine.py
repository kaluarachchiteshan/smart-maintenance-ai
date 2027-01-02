"""Engine detail: sensor trends, RUL gauge, top factors, failure mode and economics."""

from __future__ import annotations

import components as ui
import streamlit as st

platform = ui.page_header("Engine detail")
fleet = platform.fleet_predictions()
codes = sorted(fleet["asset_code"])
if not codes:
    st.info("No engines in the fleet.")
    st.stop()

default = st.session_state.get("selected_asset", fleet["asset_code"].iloc[0])
code = st.selectbox("Engine", codes, index=codes.index(default) if default in codes else 0)
st.session_state["selected_asset"] = code
detail = platform.asset_detail(code)
pred, asset = detail["prediction"], detail["asset"]

st.markdown(
    f"### {code} {ui.risk_chip(pred['risk'])}  \n"
    f"{asset.get('name', '')} - {asset.get('line') or '-'} - criticality "
    f"{asset.get('criticality', '-')} - status {ui.humanize(asset.get('status'))}",
    unsafe_allow_html=True,
)

cols = st.columns(5)
cols[0].metric("Predicted RUL", ui.fmt_number(pred["rul_mean"], 0, " cycles"))
cols[1].metric("Lower bound", ui.fmt_number(pred["rul_lower"], 0, " cycles"))
cols[2].metric("Upper bound", ui.fmt_number(pred["rul_upper"], 0, " cycles"))
cols[3].metric("Cycles flown", int(pred["cycle"]))
cols[4].metric("Failure mode", ui.humanize(pred.get("failure_mode")))

gauge_col, factor_col = st.columns(2)
with gauge_col:
    st.subheader("RUL interval")
    st.plotly_chart(
        ui.rul_gauge_figure(pred["rul_mean"], pred["rul_lower"], pred["rul_upper"]),
        width="stretch",
    )
    st.caption("Needle bar: mean RUL. Black tick: lower bound that sets the risk level.")
with factor_col:
    st.subheader("Top factors (SHAP)")
    if detail["top_factors"]:
        st.plotly_chart(ui.factors_figure(detail["top_factors"]), width="stretch")
        st.caption("Negative values pull the predicted RUL down, i.e. signal degradation.")
    else:
        st.info(
            "The served model has no SHAP explainer (explanations come with the "
            "gradient-boosted model)."
        )

st.subheader("Sensor trends")
descriptions = detail["sensor_descriptions"]
chosen = st.multiselect(
    "Sensors",
    detail["sensors"],
    default=detail["sensors"][:6],
    format_func=lambda s: f"{s} - {descriptions.get(s, s)}",
)
if chosen:
    st.plotly_chart(
        ui.sensor_trend_figure(detail["history"], chosen, descriptions),
        width="stretch",
    )

st.subheader("Maintenance economics")
econ = platform.maintenance_economics(code)
ecols = st.columns(4)
ecols[0].metric(
    "Optimal intervention",
    f"in {econ['optimal_cycles']:.0f} cycles",
    help=f"About {econ['optimal_days']:.1f} days; plan by {econ['recommended_date']:%Y-%m-%d}",
)
ecols[1].metric("P(failure before it)", ui.fmt_pct(econ["failure_probability"]))
ecols[2].metric("Saving vs run-to-failure", ui.fmt_pct(econ["savings_fraction"], 0))
ecols[3].metric("Saving per engine life", ui.fmt_money(econ["savings_per_engine_life"]))
st.plotly_chart(ui.economics_figure(econ), width="stretch")
cm = econ["cost_model"]
st.caption(
    f"Cost model: planned {ui.fmt_money(cm['total_preventive'])} vs unplanned "
    f"{ui.fmt_money(cm['total_corrective'])} per event (downtime included)."
)

st.subheader("Open work orders")
orders = detail["open_work_orders"]
if orders:
    st.dataframe(ui.work_orders_table(orders), hide_index=True, width="stretch")
else:
    st.caption("No open work orders for this engine.")
