"""Schedule, KPI, drift and copilot endpoints plus cross-cutting behaviour."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from smart_maintenance.api import create_app

from . import synthetic_platform


@pytest.fixture
def platform(tmp_path_factory):
    return synthetic_platform(tmp_path_factory)


@pytest.fixture
def client(platform):
    with TestClient(create_app(platform)) as test_client:
        yield test_client


def test_schedule_after_sync(client):
    client.post("/api/v1/work-orders/sync")
    response = client.get(
        "/api/v1/schedule", params={"horizon_days": 10, "time_limit_s": 1, "method": "greedy"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["horizon_days"] == 10
    assert body["solver"].startswith("greedy")
    assert body["assignments"]
    techs = {t["name"]: set(t["skills"]) for t in client.get("/api/v1/technicians").json()}
    for job in body["assignments"]:
        assert job["required_skill"] in techs[job["technician_id"]]
        assert 0 <= job["day"] < 10
        assert job["start"] < job["finish"]
    assert {u["technician_id"] for u in body["utilisation"]} == set(techs)
    for item in body["unscheduled"]:
        assert item["reason"] in {
            "no_qualified_technician",
            "released_after_horizon",
            "no_feasible_slot",
            "capacity_exhausted",
        }


def test_schedule_validates_parameters(client):
    assert client.get("/api/v1/schedule", params={"horizon_days": 0}).status_code == 422
    assert client.get("/api/v1/schedule", params={"method": "magic"}).status_code == 422


def test_kpis(client):
    body = client.get("/api/v1/kpis", params={"window_days": 365}).json()
    assert body["window"]["days"] == 365
    assert body["reliability"]["failures"] >= 1
    assert body["backlog"]["total"] >= 1
    assert set(body["backlog"]["by_priority"]) == {"critical", "high", "medium", "low"}
    assert body["costs"]["total_cost"] > 0
    assert client.get("/api/v1/kpis", params={"window_days": 0}).status_code == 422


def test_drift(client, platform):
    body = client.get("/api/v1/drift").json()
    assert body["available"] is True
    assert body["status"] in {"ok", "warn", "alert"}
    assert {f["feature"] for f in body["features"]} == set(platform.bundle.pipeline.sensors)


def test_copilot_answers_with_sources(client):
    body = client.post(
        "/api/v1/copilot/ask", json={"question": "Which engines need attention first?"}
    ).json()
    assert body["answer"]
    assert body["intent"]
    howto = client.post(
        "/api/v1/copilot/ask",
        json={
            "question": "How do I do a borescope inspection?",
            "history": [{"role": "user", "content": "hello"}],
        },
    ).json()
    assert howto["sources"]
    assert client.post("/api/v1/copilot/ask", json={"question": ""}).status_code == 422


def test_request_id_generated_and_cors(client):
    response = client.get("/health")
    assert len(response.headers["X-Request-ID"]) == 32
    assert "X-Process-Time-Ms" in response.headers
    preflight = client.options(
        "/api/v1/fleet",
        headers={"Origin": "http://localhost:8501", "Access-Control-Request-Method": "GET"},
    )
    assert preflight.headers["access-control-allow-origin"] == "http://localhost:8501"
    # Malformed incoming ids are replaced rather than echoed.
    weird = client.get("/health", headers={"X-Request-ID": "bad id with spaces"})
    assert weird.headers["X-Request-ID"] != "bad id with spaces"


def test_openapi_documents_tags_and_routes(client):
    spec = client.get("/openapi.json").json()
    assert {t["name"] for t in spec["tags"]} >= {"fleet", "work orders", "planning", "copilot"}
    for path in (
        "/api/v1/fleet",
        "/api/v1/assets/{code}",
        "/api/v1/predict",
        "/api/v1/work-orders/{number}/assign",
        "/api/v1/schedule",
        "/api/v1/assets/{code}/economics",
    ):
        assert path in spec["paths"]


def test_lazy_platform_factory_runs_at_startup(platform):
    calls = []

    def factory():
        calls.append(1)
        return platform

    app = create_app(platform_factory=factory, cors_origins=["*"])
    assert calls == []
    with TestClient(app) as test_client:
        assert test_client.get("/health").status_code == 200
    assert calls == [1]


def test_missing_platform_is_503():
    from smart_maintenance.api.deps import get_platform

    class _State:
        platform = None

    class _App:
        state = _State()

    class _Request:
        app = _App()

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as err:
        get_platform(_Request())  # type: ignore[arg-type]
    assert err.value.status_code == 503
