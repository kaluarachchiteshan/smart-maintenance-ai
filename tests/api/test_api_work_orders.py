"""Work-order endpoints: sync, create, list, lifecycle transitions and error mapping."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from smart_maintenance.api import create_app

from . import synthetic_platform


@pytest.fixture
def client(tmp_path_factory):
    app = create_app(synthetic_platform(tmp_path_factory))
    with TestClient(app) as test_client:
        yield test_client


def _create(client, **overrides):
    payload = {
        "asset_code": "ENG-003",
        "title": "Borescope HPC stage 5",
        "type": "corrective",
        "priority": "high",
        "required_skill": "borescope",
        "estimated_hours": 3,
    }
    payload.update(overrides)
    return client.post("/api/v1/work-orders", json=payload)


def test_sync_is_idempotent(client):
    first = client.post("/api/v1/work-orders/sync").json()
    assert first["created"] >= 1
    assert len(first["created_numbers"]) == first["created"]
    second = client.post("/api/v1/work-orders/sync").json()
    assert second["created"] == 0
    assert second["skipped_reasons"]["duplicate"] == first["created"]


def test_list_filters(client):
    client.post("/api/v1/work-orders/sync")
    orders = client.get("/api/v1/work-orders").json()
    assert orders
    open_orders = client.get("/api/v1/work-orders", params={"status": "open"}).json()
    assert open_orders and all(o["status"] == "open" for o in open_orders)
    done = client.get("/api/v1/work-orders", params={"status": ["completed", "cancelled"]})
    assert all(o["status"] in {"completed", "cancelled"} for o in done.json())
    code = open_orders[0]["asset_code"]
    by_asset = client.get("/api/v1/work-orders", params={"asset_code": code}).json()
    assert by_asset and all(o["asset_code"] == code for o in by_asset)
    assert len(client.get("/api/v1/work-orders", params={"limit": 1}).json()) == 1
    assert client.get("/api/v1/work-orders", params={"status": "paused"}).status_code == 422


def test_full_lifecycle(client):
    created = _create(client)
    assert created.status_code == 201
    number = created.json()["number"]
    assert client.get(f"/api/v1/work-orders/{number}").json()["status"] == "open"

    techs = client.get("/api/v1/technicians").json()
    qualified = next(t for t in techs if "borescope" in t["skills"])
    assigned = client.post(
        f"/api/v1/work-orders/{number}/assign", json={"technician_id": qualified["id"]}
    )
    assert assigned.status_code == 200
    assert assigned.json()["technician"] == qualified["name"]
    assert client.post(f"/api/v1/work-orders/{number}/start").json()["status"] == "in_progress"
    done = client.post(
        f"/api/v1/work-orders/{number}/complete", json={"actual_hours": 2.0, "notes": "ok"}
    ).json()
    assert done["status"] == "completed"
    assert done["labour_cost"] == pytest.approx(2.0 * qualified["hourly_rate"])


def test_invalid_transition_is_409(client):
    number = _create(client).json()["number"]
    response = client.post(f"/api/v1/work-orders/{number}/start")
    assert response.status_code == 409
    assert "cannot go from open to in_progress" in response.json()["detail"]
    assert client.post(f"/api/v1/work-orders/{number}/cancel").status_code == 200
    again = client.post(f"/api/v1/work-orders/{number}/cancel", json={"reason": "dup"})
    assert again.status_code == 409


def test_unqualified_assignment_is_409(client):
    number = _create(client).json()["number"]
    techs = client.get("/api/v1/technicians").json()
    unqualified = next(t for t in techs if "borescope" not in t["skills"])
    response = client.post(
        f"/api/v1/work-orders/{number}/assign", json={"technician_id": unqualified["id"]}
    )
    assert response.status_code == 409
    assert "lacks required skill" in response.json()["detail"]


def test_not_found_and_validation_errors(client):
    assert client.get("/api/v1/work-orders/WO-1999-00001").status_code == 404
    assert _create(client, asset_code="ENG-999").status_code == 404
    number = _create(client).json()["number"]
    missing_tech = client.post(f"/api/v1/work-orders/{number}/assign", json={"technician_id": 9999})
    assert missing_tech.status_code == 404
    assert _create(client, priority="urgent").status_code == 422
    assert _create(client, estimated_hours=-1).status_code == 422
    assert _create(client, title="   ").status_code == 422  # ValueError from the service
    negative = client.post(f"/api/v1/work-orders/{number}/complete", json={"actual_hours": -1})
    assert negative.status_code == 422
