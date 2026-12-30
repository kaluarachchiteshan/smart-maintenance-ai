from __future__ import annotations

import pytest
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError

from smart_maintenance.cmms.db import (
    init_db,
    make_engine,
    make_session_factory,
    session_scope,
    utcnow,
)
from smart_maintenance.cmms.models import Area, Site


def test_init_db_creates_all_tables(engine):
    tables = set(inspect(engine).get_table_names())
    assert {
        "cmms_sites",
        "cmms_areas",
        "cmms_production_lines",
        "cmms_assets",
        "cmms_technicians",
        "cmms_spare_parts",
        "cmms_work_orders",
        "cmms_work_order_parts",
        "cmms_failure_events",
    } <= tables


def test_init_db_is_idempotent(engine):
    init_db(engine)
    assert "cmms_sites" in inspect(engine).get_table_names()


def test_sqlite_foreign_keys_enforced(engine):
    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1
    factory = make_session_factory(engine)
    with factory() as session:
        session.add(Area(site_id=999, name="orphan"))
        with pytest.raises(IntegrityError):
            session.flush()


def test_session_scope_commits(engine):
    factory = make_session_factory(engine)
    with session_scope(factory) as session:
        session.add(Site(name="A"))
    with factory() as session:
        assert session.scalar(select(Site.name)) == "A"


def test_session_scope_rolls_back_on_error(engine):
    factory = make_session_factory(engine)
    with pytest.raises(RuntimeError), session_scope(factory) as session:
        session.add(Site(name="B"))
        session.flush()
        raise RuntimeError("boom")
    with factory() as session:
        assert session.scalar(select(Site)) is None


def test_file_database(tmp_path):
    url = f"sqlite:///{tmp_path / 'cmms.db'}"
    eng = make_engine(url)
    init_db(eng)
    with session_scope(make_session_factory(eng)) as session:
        session.add(Site(name="Disk"))
    with make_session_factory(eng)() as session:
        assert session.scalar(select(Site.name)) == "Disk"
    eng.dispose()


def test_default_url_comes_from_settings(monkeypatch, tmp_path):
    from smart_maintenance import config

    monkeypatch.setenv("SM_DATABASE_URL", f"sqlite:///{tmp_path / 'settings.db'}")
    config.get_settings.cache_clear()
    try:
        eng = make_engine()
        assert str(eng.url).endswith("settings.db")
        eng.dispose()
    finally:
        config.get_settings.cache_clear()


def test_utcnow_is_naive():
    assert utcnow().tzinfo is None
