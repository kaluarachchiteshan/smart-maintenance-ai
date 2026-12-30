"""Database plumbing for the CMMS: declarative base, engines, sessions and schema setup."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

__all__ = [
    "Base",
    "init_db",
    "make_engine",
    "make_session_factory",
    "session_scope",
    "utcnow",
]


class Base(DeclarativeBase):
    """Declarative base shared by every CMMS entity."""


def utcnow() -> datetime:
    """Return the current UTC time as a naive datetime.

    SQLite does not persist timezone information, so all CMMS timestamps are stored
    as naive values that are implicitly UTC.
    """
    return datetime.now(UTC).replace(tzinfo=None)


def _is_memory_sqlite(url: str) -> bool:
    return url.startswith("sqlite") and (":memory:" in url or url.rstrip("/").endswith(":"))


def _enable_sqlite_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
    finally:
        cursor.close()


def make_engine(url: str | None = None, *, echo: bool = False) -> Engine:
    """Create an SQLAlchemy engine.

    Args:
        url: Database URL. Defaults to the ``database_url`` from the application settings.
        echo: Log every SQL statement (useful when debugging).

    For SQLite the engine enforces foreign keys on every connection, and in-memory
    databases share a single connection so that all sessions see the same data.
    """
    if url is None:
        from smart_maintenance.config import get_settings

        url = get_settings().database_url

    kwargs: dict[str, Any] = {}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if _is_memory_sqlite(url):
            kwargs["poolclass"] = StaticPool

    engine = create_engine(url, echo=echo, **kwargs)
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", _enable_sqlite_foreign_keys)
    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a session factory bound to ``engine``.

    ``expire_on_commit`` is disabled so that objects stay usable after a commit, which
    suits service-layer code returning ORM instances to callers.
    """
    return sessionmaker(bind=engine, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all CMMS tables that do not exist yet."""
    from smart_maintenance.cmms import models  # noqa: F401  (registers the mappers)

    Base.metadata.create_all(engine)


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Provide a transactional scope: commit on success, roll back on error, always close."""
    session = factory()
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()
