"""Deterministic demo plant: hierarchy, engines, technicians, spare parts and history.

The synthetic history (failures with corrective work orders, preventive inspections
and a small open backlog) makes every KPI non-empty out of the box. All random
choices come from a seeded :class:`random.Random`, so the same ``seed`` and ``now``
always yield the same plant.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, time, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from smart_maintenance.cmms.db import utcnow
from smart_maintenance.cmms.models import (
    Area,
    Asset,
    AssetStatus,
    FailureEvent,
    ProductionLine,
    Shift,
    Site,
    SparePart,
    Technician,
    WorkOrderPriority,
    WorkOrderType,
)
from smart_maintenance.cmms.workorders import assign, complete, create_work_order, start

__all__ = ["DEMO_SITE_NAME", "SeedResult", "seed_demo_plant"]

DEMO_SITE_NAME = "Colombo Turbine Overhaul Plant"

_LAYOUT: tuple[tuple[str, tuple[str, str]], ...] = (
    ("Module Overhaul Hall", ("Fan & LPC Module Line", "HPC Module Line")),
    ("Hot Section & Test Area", ("HPT/LPT Module Line", "Engine Test Cell Line")),
)

_TECHNICIANS: tuple[tuple[str, tuple[str, ...], Shift, float], ...] = (
    ("Nimal Perera", ("mechanical", "borescope"), Shift.DAY, 42.0),
    ("Kasun Silva", ("mechanical",), Shift.DAY, 35.0),
    ("Dilani Fernando", ("electrical", "vibration"), Shift.DAY, 40.0),
    ("Ruwan Jayasinghe", ("vibration", "mechanical"), Shift.NIGHT, 38.0),
    ("Tharindu Bandara", ("borescope",), Shift.NIGHT, 45.0),
    ("Sanduni Wickramasinghe", ("electrical",), Shift.DAY, 36.0),
    ("Chamara Dissanayake", ("mechanical", "electrical"), Shift.NIGHT, 39.0),
    ("Ishara Gunawardena", ("borescope", "vibration"), Shift.DAY, 48.0),
)

# sku, name, on hand, reorder level, lead time (days), unit cost
_PARTS: tuple[tuple[str, str, int, int, int, float], ...] = (
    ("FAN-BLADE", "Fan blade, titanium wide-chord", 12, 6, 45, 18500.0),
    ("HPC-BLADE", "HPC rotor blade, stages 3-9", 60, 24, 30, 2400.0),
    ("HPT-BLADE", "HPT single-crystal turbine blade", 16, 8, 60, 9800.0),
    ("LPT-BLADE", "LPT turbine blade", 20, 8, 40, 3100.0),
    ("BRG-MAIN", "Main shaft ball bearing #3", 6, 3, 35, 7200.0),
    ("BRG-ROLLER", "Roller bearing #4", 5, 3, 35, 5400.0),
    ("SEAL-LAB", "Labyrinth seal kit", 10, 4, 21, 1350.0),
    ("SEAL-OIL", "Carbon oil seal", 14, 6, 14, 420.0),
    ("FUEL-NOZ", "Fuel nozzle assembly", 18, 10, 28, 2900.0),
    ("SNS-EGT", "EGT thermocouple probe", 4, 6, 10, 650.0),
    ("SNS-PRS", "P30 pressure transducer", 8, 4, 12, 980.0),
    ("SNS-VIB", "Accelerometer vibration sensor", 7, 4, 12, 760.0),
    ("FLT-OIL", "Oil filter element", 40, 15, 7, 85.0),
    # Consumables and parts referenced by the maintenance procedures
    ("HPC-WASH", "Compressor wash kit (detergent and nozzle set)", 15, 5, 7, 240.0),
    ("FAN-SHIM", "Fan blade root shim set", 30, 10, 14, 95.0),
    ("FLT-FUEL", "Fuel filter element", 25, 10, 7, 120.0),
    ("VLV-BLEED", "HPT/LPT coolant bleed valve", 4, 2, 30, 4100.0),
    ("SEAL-BSC", "Borescope port plug seal", 40, 15, 7, 18.0),
    ("SNS-T24", "T24 LPC outlet temperature probe", 6, 3, 10, 590.0),
    ("SNS-T30", "T30 HPC outlet temperature probe", 6, 3, 10, 640.0),
    ("LOTO-KIT", "Lock-out/tag-out kit", 6, 2, 5, 160.0),
)

_FAILURE_MODES: tuple[tuple[str, str], ...] = (
    ("hpc_degradation", "borescope"),
    ("fan_degradation", "mechanical"),
    ("bearing_wear", "vibration"),
    ("sensor_fault", "electrical"),
    ("combustor_fault", "mechanical"),
)


@dataclass(frozen=True, slots=True)
class SeedResult:
    """Counts of the objects created by :func:`seed_demo_plant`."""

    site_id: int
    areas: int
    lines: int
    assets: int
    technicians: int
    spare_parts: int
    failure_events: int
    work_orders: int


def _pick_technician(rng: random.Random, technicians: list[Technician], skill: str) -> Technician:
    qualified = [t for t in technicians if t.has_skill(skill)]
    return rng.choice(qualified)


def seed_demo_plant(
    session: Session,
    n_engines: int = 100,
    *,
    seed: int = 42,
    now: datetime | None = None,
) -> SeedResult:
    """Populate an empty database with the demo turbofan overhaul plant.

    Args:
        session: Open session; the caller commits.
        n_engines: Number of engine assets (``ENG-001`` ... with ``unit_id`` 1..n).
        seed: Random seed for the synthetic history.
        now: Reference time for the history (default: today at midnight UTC).

    Raises:
        ValueError: if ``n_engines`` is not positive or the demo site already exists.
    """
    if n_engines <= 0:
        raise ValueError("n_engines must be positive")
    if session.scalar(select(Site).where(Site.name == DEMO_SITE_NAME)) is not None:
        raise ValueError(f"'{DEMO_SITE_NAME}' is already seeded")

    rng = random.Random(seed)
    now = now or datetime.combine(utcnow().date(), time.min)

    site = Site(name=DEMO_SITE_NAME, location="Colombo, Sri Lanka")
    lines: list[ProductionLine] = []
    for area_name, line_names in _LAYOUT:
        area = Area(name=area_name)
        site.areas.append(area)
        for line_name in line_names:
            line = ProductionLine(name=line_name)
            area.lines.append(line)
            lines.append(line)
    session.add(site)

    assets: list[Asset] = []
    for unit in range(1, n_engines + 1):
        asset = Asset(
            code=f"ENG-{unit:03d}",
            name=f"Turbofan engine #{unit}",
            asset_type="turbofan_engine",
            unit_id=unit,
            criticality=rng.randint(2, 5),
            install_date=(now - timedelta(days=rng.randint(730, 2190))).date(),
            status=AssetStatus.OPERATIONAL,
            line=lines[(unit - 1) % len(lines)],
        )
        assets.append(asset)
    session.add_all(assets)

    technicians = [
        Technician(name=name, skills=list(skills), shift=shift, hourly_rate=rate, active=True)
        for name, skills, shift, rate in _TECHNICIANS
    ]
    session.add_all(technicians)

    parts = [
        SparePart(
            sku=sku,
            name=name,
            quantity_on_hand=on_hand,
            quantity_reserved=0,
            reorder_level=reorder,
            lead_time_days=lead,
            unit_cost=cost,
        )
        for sku, name, on_hand, reorder, lead, cost in _PARTS
    ]
    session.add_all(parts)
    session.flush()

    work_orders = 0
    failure_events = 0

    # Historical failures over the past year, each repaired by a corrective work order.
    failed_assets = rng.sample(assets, k=max(1, min(len(assets), n_engines // 6)))
    for asset in failed_assets:
        mode, skill = rng.choice(_FAILURE_MODES)
        occurred = now - timedelta(days=rng.randint(15, 350), hours=rng.randint(0, 23))
        downtime = round(rng.uniform(6.0, 72.0), 1)
        repaired = occurred + timedelta(hours=downtime)
        wo = create_work_order(
            session,
            asset,
            f"Corrective repair {asset.code}: {mode}",
            description=f"Unplanned removal after {mode.replace('_', ' ')}.",
            wo_type=WorkOrderType.CORRECTIVE,
            priority=WorkOrderPriority.CRITICAL,
            required_skill=skill,
            estimated_hours=round(downtime * 0.6, 1),
            failure_mode=mode,
            now=occurred,
        )
        assign(session, wo, _pick_technician(rng, technicians, skill))
        start(session, wo, now=occurred + timedelta(hours=1))
        complete(session, wo, round(downtime * rng.uniform(0.4, 0.8), 1), now=repaired)
        wo.parts_cost = round(rng.uniform(500.0, 25000.0), 2)
        session.add(
            FailureEvent(
                asset=asset,
                work_order=wo,
                occurred_at=occurred,
                repaired_at=repaired,
                failure_mode=mode,
                downtime_hours=downtime,
            )
        )
        failure_events += 1
        work_orders += 1

    # Completed preventive inspections.
    for asset in rng.sample(assets, k=max(1, min(len(assets), n_engines // 4))):
        created = now - timedelta(days=rng.randint(10, 300))
        wo = create_work_order(
            session,
            asset,
            f"Scheduled borescope inspection {asset.code}",
            wo_type=WorkOrderType.PREVENTIVE,
            priority=WorkOrderPriority.LOW,
            required_skill="borescope",
            estimated_hours=4.0,
            now=created,
        )
        assign(session, wo, _pick_technician(rng, technicians, "borescope"))
        start(session, wo, now=created + timedelta(days=1))
        complete(
            session,
            wo,
            round(rng.uniform(3.0, 6.0), 1),
            now=created + timedelta(days=1, hours=5),
        )
        work_orders += 1

    # A small open backlog, with a few degraded engines.
    for asset in rng.sample(assets, k=max(1, min(len(assets), n_engines // 20))):
        asset.status = AssetStatus.DEGRADED
        create_work_order(
            session,
            asset,
            f"Investigate vibration trend {asset.code}",
            wo_type=WorkOrderType.CORRECTIVE,
            priority=rng.choice(list(WorkOrderPriority)),
            required_skill="vibration",
            estimated_hours=6.0,
            due_date=now + timedelta(days=rng.randint(-3, 14)),
            now=now - timedelta(days=rng.randint(1, 7)),
        )
        work_orders += 1

    session.flush()
    return SeedResult(
        site_id=site.id,
        areas=len(site.areas),
        lines=len(lines),
        assets=len(assets),
        technicians=len(technicians),
        spare_parts=len(parts),
        failure_events=failure_events,
        work_orders=work_orders,
    )
