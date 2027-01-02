"""Work orders: sync from predictions, browse and move through the lifecycle."""

from __future__ import annotations

import components as ui
import streamlit as st

from smart_maintenance.cmms.inventory import InventoryError
from smart_maintenance.cmms.workorders import WorkOrderError
from smart_maintenance.platform import PlatformError

platform = ui.page_header(
    "Work orders", "AI-generated predictive work orders and the maintenance backlog."
)

sync_col, info_col = st.columns([1, 3])
if sync_col.button("Sync from predictions", type="primary", width="stretch"):
    result = platform.sync_work_orders()
    st.session_state["last_sync"] = result
if "last_sync" in st.session_state:
    r = st.session_state["last_sync"]
    info_col.success(
        f"Created {r['created']}, escalated {r['escalated']}, skipped {r['skipped']} "
        f"({', '.join(f'{k}: {v}' for k, v in r['skipped_reasons'].items()) or 'none'})."
    )

f1, f2, f3 = st.columns(3)
statuses = f1.multiselect(
    "Status",
    list(ui.STATUS_LABELS),
    default=list(ui.ACTIVE_STATUSES),
    format_func=ui.STATUS_LABELS.get,
)
priorities = f2.multiselect(
    "Priority", list(ui.RISK_ORDER), default=list(ui.RISK_ORDER), format_func=ui.risk_label
)
asset_filter = f3.text_input("Asset code", placeholder="e.g. ENG-007").strip()

rows = platform.list_work_orders(status=statuses or None, asset_code=asset_filter or None)
rows = [r for r in rows if r["priority"] in priorities]
st.dataframe(ui.work_orders_table(rows), hide_index=True, width="stretch")
st.caption(f"{len(rows)} work orders")

st.subheader("Update a work order")
active = [r for r in rows if r["status"] in ui.ACTIVE_STATUSES]
if not active:
    st.caption("No active work orders in the current filter.")
    st.stop()

labels = {r["number"]: f"{r['number']} - {r['asset_code']} - {r['title']}" for r in active}
number = st.selectbox("Work order", list(labels), format_func=labels.get)
order = next(r for r in active if r["number"] == number)
with st.expander("Details", expanded=False):
    st.text(order["description"] or "-")
    if order["parts"]:
        st.dataframe(order["parts"], hide_index=True)
    if order["notes"]:
        st.caption(order["notes"])

action = st.radio(
    "Action",
    ui.allowed_actions(order["status"]),
    horizontal=True,
    format_func=str.capitalize,
)

with st.form("transition"):
    technician_id = hours = notes = reason = None
    if action == "assign":
        techs = ui.qualified_technicians(platform.list_technicians(), order["required_skill"])
        if not techs:
            st.warning(f"No active technician holds skill '{order['required_skill']}'.")
        options = {t["id"]: f"{t['name']} ({', '.join(t['skills'])}, {t['shift']})" for t in techs}
        technician_id = st.selectbox("Technician", list(options), format_func=options.get)
    elif action == "complete":
        hours = st.number_input(
            "Actual hours", min_value=0.0, value=float(order["estimated_hours"] or 1.0), step=0.5
        )
        notes = st.text_input("Completion notes")
    elif action == "cancel":
        reason = st.text_input("Reason")
    submitted = st.form_submit_button(f"Apply: {action}")

if submitted:
    try:
        if action == "assign":
            if technician_id is None:
                raise ValueError("Pick a technician")
            platform.assign_work_order(number, technician_id)
        elif action == "start":
            platform.start_work_order(number)
        elif action == "complete":
            platform.complete_work_order(number, float(hours), notes=notes or None)
        elif action == "cancel":
            platform.cancel_work_order(number, reason=reason or None)
    except (WorkOrderError, InventoryError, PlatformError, ValueError) as exc:
        st.error(str(exc))
    else:
        st.toast(f"{number}: {action} done")
        st.rerun()
