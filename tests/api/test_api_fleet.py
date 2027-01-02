"""Fleet, asset, prediction and economics endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from smart_maintenance.api import create_app
from smart_maintenance.data.loader import load_split

from . import N_UNITS, synthetic_platform, trained_dirs


@pytest.fixture
def client(tmp_path_factory):
    app = create_app(synthetic_platform(tmp_path_factory))
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_model_and_fleet(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["subset"] == "FD001"
    assert body["model_version"].startswith("rul-fd001")
    assert body["engines"] == N_UNITS


def test_fleet_lists_every_engine_most_urgent_first(client):
    body = client.get("/api/v1/fleet").json()
    items = body["items"]
    assert len(items) == N_UNITS
    assert body["summary"]["engines"] == N_UNITS
    order = ["critical", "high", "medium", "low"]
    ranks = [order.index(i["risk"]) for i in items]
    assert ranks == sorted(ranks)
    first = items[0]
    assert first["asset_code"].startswith("ENG-")
    assert first["rul_lower"] <= first["rul_mean"] <= first["rul_upper"]
    assert isinstance(first["top_factors"], list)


def test_fleet_filters_by_risk_and_limit(client):
    items = client.get("/api/v1/fleet").json()["items"]
    risk = items[0]["risk"]
    filtered = client.get("/api/v1/fleet", params={"risk": risk}).json()["items"]
    assert filtered and all(i["risk"] == risk for i in filtered)
    assert len(client.get("/api/v1/fleet", params={"limit": 2}).json()["items"]) == 2
    assert client.get("/api/v1/fleet", params={"risk": "extreme"}).status_code == 422


def test_asset_detail_with_and_without_history(client):
    code = client.get("/api/v1/fleet").json()["items"][0]["asset_code"]
    body = client.get(f"/api/v1/assets/{code}").json()
    assert body["asset"]["code"] == code
    assert body["prediction"]["asset_code"] == code
    history = body["history"]
    assert set(history) == {"cycle", *body["sensors"]}
    assert len({len(v) for v in history.values()}) == 1
    lean = client.get(f"/api/v1/assets/{code}", params={"include_history": False}).json()
    assert lean["history"] is None


def test_unknown_asset_is_404_with_request_id(client):
    response = client.get("/api/v1/assets/ENG-999", headers={"X-Request-ID": "trace-123"})
    assert response.status_code == 404
    assert response.json() == {"detail": "asset 'ENG-999' not found", "request_id": "trace-123"}
    assert response.headers["X-Request-ID"] == "trace-123"


def test_economics_endpoint(client):
    code = client.get("/api/v1/fleet").json()["items"][0]["asset_code"]
    body = client.get(f"/api/v1/assets/{code}/economics").json()
    assert body["asset_code"] == code
    assert body["optimal_cycles"] > 0
    assert body["savings_fraction"] > 0
    assert len(body["curve"]) == 40
    assert client.get("/api/v1/assets/ENG-999/economics").status_code == 404


def test_predict_scores_raw_history(client, tmp_path_factory):
    raw, _ = trained_dirs(tmp_path_factory)
    history = load_split("FD001", "test", raw)
    rows = history[history["unit"].isin([2, 3])].to_dict(orient="records")
    response = client.post("/api/v1/predict", json={"rows": rows})
    assert response.status_code == 200
    body = response.json()
    assert [p["unit"] for p in body["predictions"]] == [2, 3]
    for p in body["predictions"]:
        assert p["rul_lower"] <= p["rul_mean"] <= p["rul_upper"]
        assert p["risk"] in {"critical", "high", "medium", "low"}


def test_predict_rejects_incomplete_rows(client):
    assert client.post("/api/v1/predict", json={"rows": []}).status_code == 422
    bad = client.post("/api/v1/predict", json={"rows": [{"unit": 1, "cycle": 1, "s_1": 1.0}]})
    assert bad.status_code == 422


def test_model_info(client):
    body = client.get("/api/v1/model").json()
    assert body["model"] == "linear"
    assert body["registry"][0]["stage"] == "production"
    assert "rmse" in body["metrics"]
