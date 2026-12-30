"""Shared fixtures: an in-memory CMMS database and a small reference plant."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from smart_maintenance.cmms.db import init_db, make_engine, make_session_factory
from smart_maintenance.cmms.models import (
    Area,
    Asset,
    ProductionLine,
    Shift,
    Site,
    SparePart,
    Technician,
)

NOW = datetime(2026, 6, 1, 12, 0, 0)


@dataclass
class Plant:
    """Handles to the objects of the reference plant."""

    site: Site
    line: ProductionLine
    assets: list[Asset]
    mech: Technician
    elec: Technician
    inactive: Technician
    parts: dict[str, SparePart]


@pytest.fixture
def engine() -> Iterator[Engine]:
    eng = make_engine("sqlite://")
    init_db(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def session(engine: Engine) -> Iterator[Session]:
    factory = make_session_factory(engine)
    with factory() as sess:
        yield sess


@pytest.fixture
def plant(session: Session) -> Plant:
    site = Site(name="Test Site")
    area = Area(name="Area 1")
    line = ProductionLine(name="Line 1")
    site.areas.append(area)
    area.lines.append(line)
    assets = [
        Asset(
            code=f"ENG-{i:03d}",
            name=f"Engine {i}",
            unit_id=i,
            criticality=3,
            install_date=date(2020, 1, 1),
            line=line,
        )
        for i in (1, 2, 3)
    ]
    mech = Technician(name="Mech", skills=["mechanical", "Borescope"], hourly_rate=40.0)
    elec = Technician(name="Elec", skills=["electrical"], shift=Shift.NIGHT, hourly_rate=50.0)
    inactive = Technician(name="Gone", skills=["mechanical"], hourly_rate=30.0, active=False)
    parts = {
        sku: SparePart(
            sku=sku,
            name=sku.title(),
            quantity_on_hand=qty,
            reorder_level=reorder,
            lead_time_days=10,
            unit_cost=cost,
        )
        for sku, qty, reorder, cost in (
            ("HPC-BLADE", 10, 4, 100.0),
            ("SEAL-LAB", 1, 2, 50.0),
            ("BRG-MAIN", 5, 2, 200.0),
            ("FLT-OIL", 30, 5, 5.0),
        )
    }
    session.add_all([site, *assets, mech, elec, inactive, *parts.values()])
    session.flush()
    return Plant(site, line, assets, mech, elec, inactive, parts)
