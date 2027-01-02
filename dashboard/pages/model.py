"""Served model metrics, registry leaderboard and input drift."""

from __future__ import annotations

import components as ui
import pandas as pd
import streamlit as st

from smart_maintenance.data.loader import SENSOR_DESCRIPTIONS

platform = ui.page_header("Model & drift")
info = platform.model_info()
metrics = info["metrics"]

st.subheader(f"Served model: {info['model'] or '-'} ({info['version']})")
cols = st.columns(5)
cols[0].metric("RMSE", ui.fmt_number(metrics.get("rmse"), 2), help="Test set, last cycle")
cols[1].metric("MAE", ui.fmt_number(metrics.get("mae"), 2))
cols[2].metric("PHM08 score", ui.fmt_number(metrics.get("phm08_score"), 0))
cols[3].metric(
    "Interval coverage",
    ui.fmt_pct(metrics.get("coverage")),
    help=f"Target {info['confidence']:.0%}",
)
cols[4].metric("Interval width", ui.fmt_number(metrics.get("interval_width"), 1, " cyc"))
st.caption(
    f"{info['n_features']} features from {len(info['sensors'])} informative sensors; "
    f"SHAP explanations {'available' if info['has_explainer'] else 'not available'}."
)

st.subheader("Model comparison (test set, last cycle per engine)")
if info.get("leaderboard"):
    board = pd.DataFrame(info["leaderboard"]).round(3)
    st.dataframe(board, hide_index=True, width="stretch")
else:
    st.caption("This bundle was trained before per-model comparisons were recorded.")

st.subheader("Registry history")
if info["registry"]:
    st.dataframe(ui.registry_table(info["registry"]), hide_index=True, width="stretch")
else:
    st.caption("No registry information for this bundle.")

st.subheader("Input drift (live fleet vs training)")
report = platform.drift_report()
if report is None:
    st.info("The served model has no drift reference.")
else:
    message = report.summary()
    {"ok": st.success, "warn": st.warning, "alert": st.error}.get(report.status, st.info)(
        f"{report.status.upper()}: {message}"
    )
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(ui.drift_figure(report.features), width="stretch")
    with right:
        st.dataframe(
            ui.drift_table(report.features, SENSOR_DESCRIPTIONS),
            hide_index=True,
            width="stretch",
        )
    st.caption("PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 investigate and consider retraining.")
