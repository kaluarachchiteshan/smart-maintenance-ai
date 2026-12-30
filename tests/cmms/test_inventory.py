from __future__ import annotations

import pytest

from smart_maintenance.cmms.inventory import (
    InsufficientStockError,
    InventoryError,
    add_unreserved_line,
    consume_line,
    consume_part,
    get_part_by_sku,
    low_stock_parts,
    release_line,
    reorder_suggestions,
    reserve_part,
    restock,
)
from smart_maintenance.cmms.models import SparePart
from smart_maintenance.cmms.workorders import create_work_order


@pytest.fixture
def wo(session, plant):
    return create_work_order(session, plant.assets[0], "Repair")


def test_reserve_reduces_available(session, plant, wo):
    part = plant.parts["HPC-BLADE"]
    line = reserve_part(session, wo, part, 4)
    assert line.reserved and line.quantity == 4
    assert part.quantity_on_hand == 10
    assert part.quantity_reserved == 4
    assert part.quantity_available == 6


def test_reserve_twice_grows_line(session, plant, wo):
    part = plant.parts["HPC-BLADE"]
    reserve_part(session, wo, part, 2)
    reserve_part(session, wo, part, 3)
    assert len(wo.parts) == 1
    assert wo.parts[0].quantity == 5
    assert part.quantity_reserved == 5


def test_reserve_insufficient(session, plant, wo):
    part = plant.parts["SEAL-LAB"]
    with pytest.raises(InsufficientStockError) as excinfo:
        reserve_part(session, wo, part, 2)
    assert excinfo.value.requested == 2
    assert excinfo.value.available == 1
    assert excinfo.value.sku == "SEAL-LAB"
    assert part.quantity_reserved == 0
    assert wo.parts == []


def test_reserve_respects_other_reservations(session, plant, wo):
    other = create_work_order(session, plant.assets[1], "Other")
    part = plant.parts["BRG-MAIN"]
    reserve_part(session, other, part, 4)
    with pytest.raises(InsufficientStockError):
        reserve_part(session, wo, part, 2)


@pytest.mark.parametrize("qty", [0, -1])
def test_non_positive_quantity(session, plant, wo, qty):
    with pytest.raises(ValueError):
        reserve_part(session, wo, plant.parts["FLT-OIL"], qty)
    with pytest.raises(ValueError):
        restock(session, plant.parts["FLT-OIL"], qty)
    with pytest.raises(ValueError):
        consume_part(session, plant.parts["FLT-OIL"], qty)


def test_unreserved_line_then_reserve_after_restock(session, plant, wo):
    part = plant.parts["SEAL-LAB"]
    line = add_unreserved_line(wo, part, 3)
    assert not line.reserved
    add_unreserved_line(wo, part, 1)
    assert line.quantity == 4
    restock(session, part, 5)
    reserve_part(session, wo, part, 1)
    assert line.reserved and line.quantity == 5
    assert part.quantity_reserved == 5


def test_unreserved_line_on_reserved_line_rejected(session, plant, wo):
    part = plant.parts["FLT-OIL"]
    reserve_part(session, wo, part, 1)
    with pytest.raises(InventoryError):
        add_unreserved_line(wo, part, 1)


def test_consume_reserved_line(session, plant, wo):
    part = plant.parts["HPC-BLADE"]
    line = reserve_part(session, wo, part, 4)
    assert consume_line(line) == 400.0
    assert part.quantity_on_hand == 6
    assert part.quantity_reserved == 0
    assert line.consumed and not line.reserved
    assert consume_line(line) == 0.0  # idempotent
    with pytest.raises(InventoryError):
        reserve_part(session, wo, part, 1)


def test_consume_unreserved_line_checks_stock(session, plant, wo):
    part = plant.parts["SEAL-LAB"]
    line = add_unreserved_line(wo, part, 2)
    with pytest.raises(InsufficientStockError):
        consume_line(line)
    restock(session, part, 1)
    assert consume_line(line) == 100.0
    assert part.quantity_on_hand == 0


def test_release_line(session, plant, wo):
    part = plant.parts["BRG-MAIN"]
    line = reserve_part(session, wo, part, 2)
    release_line(line)
    assert part.quantity_reserved == 0
    assert not line.reserved
    release_line(line)
    assert part.quantity_reserved == 0


def test_consume_part_directly(session, plant):
    part = plant.parts["FLT-OIL"]
    assert consume_part(session, part, 10) == 50.0
    assert part.quantity_on_hand == 20
    with pytest.raises(InsufficientStockError):
        consume_part(session, part, 21)


def test_get_part_by_sku(session, plant):
    assert get_part_by_sku(session, "BRG-MAIN") is plant.parts["BRG-MAIN"]
    assert get_part_by_sku(session, "NOPE") is None


def test_low_stock_uses_available_quantity(session, plant, wo):
    assert [p.sku for p in low_stock_parts(session)] == ["SEAL-LAB"]
    reserve_part(session, wo, plant.parts["BRG-MAIN"], 3)  # available 2 == reorder 2
    assert [p.sku for p in low_stock_parts(session)] == ["BRG-MAIN", "SEAL-LAB"]


def test_reorder_suggestions(session, plant, wo):
    reserve_part(session, wo, plant.parts["BRG-MAIN"], 4)  # available 1, reorder 2
    suggestions = {s.sku: s for s in reorder_suggestions(session)}
    assert set(suggestions) == {"BRG-MAIN", "SEAL-LAB"}
    brg = suggestions["BRG-MAIN"]
    assert brg.order_quantity == 3  # 2 * 2 - 1
    assert brg.estimated_cost == 600.0
    assert brg.lead_time_days == 10
    assert suggestions["SEAL-LAB"].order_quantity == 3  # 2 * 2 - 1


def test_reorder_zero_level_out_of_stock(session):
    session.add(SparePart(sku="Z", name="z", quantity_on_hand=0, reorder_level=0, unit_cost=2))
    session.flush()
    [suggestion] = reorder_suggestions(session)
    assert suggestion.order_quantity == 1
