from datetime import date

import pytest

from smart_maintenance.copilot.retrieval import ManualIndex


@pytest.fixture(scope="session")
def manual_index() -> ManualIndex:
    return ManualIndex.from_directory()


@pytest.fixture
def fleet():
    # Imported lazily so the retrieval tests do not depend on the context module.
    from smart_maintenance.copilot.context import AssetSnapshot, FleetContext, WorkOrderSnapshot

    assets = [
        AssetSnapshot(
            asset_code="ENG-042",
            unit_id=42,
            rul_mean=18.0,
            rul_lower=12.0,
            rul_upper=25.0,
            risk="CRITICAL",
            failure_mode="HPC degradation",
            top_factors=[
                ("HPC outlet temperature (T30)", 0.42),
                ("HPC outlet static pressure (Ps30)", 0.31),
                ("LPT outlet temperature (T50)", 0.18),
            ],
        ),
        AssetSnapshot(
            asset_code="ENG-007",
            unit_id=7,
            rul_mean=64.0,
            rul_lower=50.0,
            rul_upper=80.0,
            risk="MEDIUM",
            failure_mode="Fan degradation",
            top_factors=[("Physical fan speed (Nf)", 0.37)],
        ),
        AssetSnapshot(
            asset_code="ENG-100",
            unit_id=100,
            rul_mean=140.0,
            rul_lower=120.0,
            rul_upper=160.0,
            risk="LOW",
        ),
        AssetSnapshot(
            asset_code="ENG-013",
            unit_id=13,
            rul_mean=35.0,
            rul_lower=28.0,
            rul_upper=44.0,
            risk="HIGH",
            failure_mode="HPC degradation",
            top_factors=[("HPC outlet temperature (T30)", 0.29)],
        ),
    ]
    orders = [
        WorkOrderSnapshot("WO-1001", "ENG-042", "OPEN", "HIGH", date(2027, 1, 5), "A. Perera"),
        WorkOrderSnapshot("WO-0990", "ENG-007", "DONE", "LOW", date(2026, 12, 1), "N. Silva"),
        WorkOrderSnapshot("WO-1002", "ENG-013", "IN_PROGRESS", "CRITICAL", "2027-01-02", None),
    ]
    return FleetContext(assets, orders)
