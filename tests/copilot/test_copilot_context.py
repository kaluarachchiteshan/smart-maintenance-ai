import pytest

from smart_maintenance.copilot.context import FleetContext, WorkOrderSnapshot


@pytest.mark.parametrize(
    "ref",
    [
        "ENG-042",
        "eng-042",
        "ENG-42",
        "eng42",
        "engine 42",
        "Engine #42",
        "unit 42",
        "unit_42",
        "asset no. 42",
        "what about engine 042?",
        "එන්ජිම 42",
        42,
        "42",
    ],
)
def test_find_asset_variants(fleet, ref):
    asset = fleet.find_asset(ref)
    assert asset is not None and asset.asset_code == "ENG-042"


def test_find_asset_unknown(fleet):
    assert fleet.find_asset("engine 999") is None
    assert fleet.find_asset("how do I wash a compressor") is None
    assert fleet.find_asset(999) is None


def test_work_order_numbers_are_not_assets(fleet):
    assert fleet.find_assets("status of WO-1001") == []


def test_find_assets_in_order(fleet):
    found = fleet.find_assets("compare unit 7 with ENG-042 and engine 7")
    assert [a.asset_code for a in found] == ["ENG-007", "ENG-042"]


def test_most_at_risk_orders_by_risk_then_rul(fleet):
    codes = [a.asset_code for a in fleet.most_at_risk(4)]
    assert codes == ["ENG-042", "ENG-013", "ENG-007", "ENG-100"]
    assert len(fleet.most_at_risk(2)) == 2


def test_risk_counts(fleet):
    assert fleet.risk_counts() == {"CRITICAL": 1, "HIGH": 1, "MEDIUM": 1, "LOW": 1}


def test_open_work_orders(fleet):
    orders = fleet.open_work_orders()
    assert [wo.number for wo in orders] == ["WO-1002", "WO-1001"]
    assert len(fleet.work_orders_for("eng-007")) == 1
    assert fleet.work_orders_for("ENG-007", open_only=True) == []


def test_prompt_text_is_compact_table(fleet):
    text = fleet.to_prompt_text(max_assets=2)
    assert "Fleet: 4 engines (CRITICAL 1, HIGH 1, MEDIUM 1, LOW 1)" in text
    assert "ENG-042 | 42 | 18 (12-25) | CRITICAL | HPC degradation" in text
    assert "HPC outlet temperature (T30) (+0.42)" in text
    assert "ENG-100" not in text
    assert "WO-1001 | ENG-042 | OPEN | HIGH | 2027-01-05 | A. Perera" in text
    assert "WO-0990" not in text


def test_empty_context():
    fleet = FleetContext()
    assert fleet.most_at_risk() == []
    assert fleet.find_asset("engine 1") is None
    assert fleet.to_prompt_text().startswith("Fleet: 0 engines")


def test_work_order_summary():
    wo = WorkOrderSnapshot("WO-1", "ENG-001", "open", "LOW")
    assert wo.is_open
    assert wo.summary() == "WO-1 (ENG-001, open, LOW, due -, unassigned)"
