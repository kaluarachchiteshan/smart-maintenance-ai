"""Smoke tests: every dashboard page renders against a synthetic platform (AppTest)."""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from . import DASHBOARD_DIR, load_components, synthetic_platform

ui = load_components()
APP = str(DASHBOARD_DIR / "app.py")
PAGES = {
    "pages/engine.py": "Engine detail",
    "pages/work_orders.py": "Work orders",
    "pages/schedule.py": "Maintenance schedule",
    "pages/kpis.py": "Maintenance KPIs",
    "pages/copilot.py": "Maintenance copilot",
    "pages/model.py": "Model & drift",
}


@pytest.fixture(scope="module")
def platform(tmp_path_factory):
    p = synthetic_platform(tmp_path_factory)
    ui.set_platform_override(p)
    yield p
    ui.set_platform_override(None)


def _run(page: str | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    if page is not None:
        at.switch_page(page)
        at.run()
    return at


def _assert_clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    # A drift alert is legitimate content (synthetic test engines stop early).
    errors = [e.value for e in at.error if not e.value.startswith("ALERT: Drift")]
    assert not errors, errors


def test_fleet_overview_is_default_page(platform):
    at = _run()
    _assert_clean(at)
    assert at.title[0].value == "Fleet overview"
    labels = [m.label for m in at.metric]
    assert {"CRITICAL", "Lowest RUL bound", "Open work orders"} <= set(labels)
    assert len(at.dataframe) == 1
    assert len(at.dataframe[0].value) == len(platform.fleet_predictions())


@pytest.mark.parametrize(("page", "title"), PAGES.items())
def test_every_page_renders(platform, page, title):
    at = _run(page)
    _assert_clean(at)
    assert at.title[0].value == title


def test_work_orders_sync_button_creates_orders(platform):
    at = _run("pages/work_orders.py")
    at.button[0].click().run()
    _assert_clean(at)
    assert any("Created" in s.value for s in at.success)
    assert platform.list_work_orders(active_only=True)


def test_copilot_chat_answers_with_sources(platform):
    at = _run("pages/copilot.py")
    at.chat_input[0].set_value("How do I do a borescope inspection?").run()
    _assert_clean(at)
    assert len(at.chat_message) == 2
    assert any("Sources:" in c.value for c in at.caption)


def test_engine_page_switches_engine(platform):
    codes = sorted(platform.fleet_predictions()["asset_code"])
    at = _run("pages/engine.py")
    at.selectbox[0].select(codes[-1]).run()
    _assert_clean(at)
    assert any(f"### {codes[-1]}" in m.value for m in at.markdown)
