"""Smart Maintenance AI dashboard.

Run with ``streamlit run dashboard/app.py``. The app uses
:class:`smart_maintenance.platform.MaintenancePlatform` in-process; configure it
with the usual ``SM_*`` environment variables (``SM_DATA_DIR``, ``SM_MODELS_DIR``,
``SM_DATABASE_URL``, ``SM_SUBSET``) or point ``SM_DASHBOARD_FACTORY`` at a
``module:function`` that returns a ready platform.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # make ``import components`` work from every page
    sys.path.insert(0, str(HERE))

st.set_page_config(
    page_title="Smart Maintenance AI",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    st.Page("pages/fleet.py", title="Fleet overview", icon=":material/dashboard:", default=True),
    st.Page("pages/engine.py", title="Engine detail", icon=":material/search:"),
    st.Page("pages/work_orders.py", title="Work orders", icon=":material/assignment:"),
    st.Page("pages/schedule.py", title="Schedule", icon=":material/calendar_month:"),
    st.Page("pages/kpis.py", title="KPIs", icon=":material/monitoring:"),
    st.Page("pages/copilot.py", title="Copilot", icon=":material/forum:"),
    st.Page("pages/model.py", title="Model & drift", icon=":material/model_training:"),
]

st.navigation(PAGES).run()
