# -*- coding: utf-8 -*-
import pytest
from fastapi.testclient import TestClient

from src.config import (
    DASHBOARD_JSON,
    METRICS_PATH,
    MODEL_PATH,
    PREDICTIONS_PATH,
    SIM_SAMPLE_PATH,
)

pytestmark = pytest.mark.skipif(
    not all(
        path.exists()
        for path in (MODEL_PATH, DASHBOARD_JSON, PREDICTIONS_PATH, METRICS_PATH, SIM_SAMPLE_PATH)
    ),
    reason="Artefacts du pipeline absents : lance `python floodguard.py`.",
)

LEVELS = ["Risque Faible", "Vigilance Jaune", "Vigilance Orange", "Alerte Rouge"]


@pytest.fixture(scope="module")
def client():
    from api.main import app

    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "roc_auc" in body["metrics"]
    assert "fr" in body["languages"]


def test_communes_and_risk_by_commune(client):
    response = client.get("/communes")
    assert response.status_code == 200
    communes = response.json()["communes"]
    assert len(communes) >= 20
    name = communes[0]["commune"]

    risk = client.get(f"/risk/{name}", params={"language": "fr"})
    assert risk.status_code == 200
    body = risk.json()
    assert body["commune"] == name
    assert body["level"] in LEVELS
    assert name in body["sms"]["message"]

    assert client.get("/risk/Atlantide").status_code == 404
    assert client.get(f"/risk/{name}", params={"language": "xx"}).status_code == 400


def test_point_risk_and_sms_preview(client):
    point = client.post("/risk/point", json={"lat": 6.47, "lon": 2.42})
    assert point.status_code == 200
    body = point.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["commune"]
    assert body["level"] in LEVELS

    sms = client.post("/sms/preview", json={"commune": "Cotonou", "score": 0.9, "language": "yo"})
    assert sms.status_code == 200
    body = sms.json()
    assert body["level"] == "Alerte Rouge"
    assert "Cotonou" in body["message"]
    assert "90" in body["message"]


def test_alerts_filtering(client):
    response = client.get("/alerts", params={"language": "fr", "min_level": "Vigilance Orange"})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == len(body["alerts"])
    assert all(alert["level"] in ("Vigilance Orange", "Alerte Rouge") for alert in body["alerts"])
    assert client.get("/alerts", params={"min_level": "Inconnu"}).status_code == 400


def test_simulate_rain_scenario(client):
    response = client.post(
        "/simulate", json={"commune": "Cotonou", "rain_delta_pct": 25.0, "language": "fr"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["simulated_score"] >= body["baseline_score"] - 0.02
    assert 0.0 <= body["simulated_score"] <= 1.0
    assert body["level"] in LEVELS


def test_predict_batch(client):
    row = {
        "flow_acc": 100.0,
        "slope": 1.0,
        "twi": 9.0,
        "hand_m": 5.0,
        "dist_water_km": 2.0,
        "precip_mean": 12.0,
        "precip_max": 40.0,
        "precip_anomaly": 1.0,
        "precip_lag1": 15.0,
        "precip_lag3": 10.0,
        "precip_lag7": 8.0,
        "precip_lag14": 6.0,
        "precip_cum3": 40.0,
        "precip_cum7": 80.0,
        "precip_cum14": 150.0,
        "landcover": "80",
    }
    response = client.post("/predict", json={"rows": [row]})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert 0.0 <= body["results"][0]["risk"] <= 1.0

    bad = client.post("/predict", json={"rows": [{"slope": 1.0}]})
    assert bad.status_code == 422
