"""API integration tests."""

from fastapi.testclient import TestClient
import pandas as pd
from datetime import datetime

from src.api.main import app
from src.api import model_loader

client = TestClient(app)


def _sample_row() -> dict:
    return (
        pd.read_csv('data/future_unseen_examples.csv', dtype={'zipcode': str})
        .iloc[0]
        .to_dict()
    )


def test_predict_full() -> None:
    sample = _sample_row()
    response = client.post('/predict', json=sample)
    assert response.status_code == 200
    data = response.json()
    assert 'predicted_price' in data
    assert data['model_version'] == model_loader.model_version
    datetime.fromisoformat(data['timestamp'])


def test_predict_minimal() -> None:
    sample = _sample_row()
    minimal = {k: sample[k] for k in [
        'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot',
        'floors', 'sqft_above', 'sqft_basement', 'zipcode'
    ]}
    response = client.post('/predict-minimal', json=minimal)
    assert response.status_code == 200
    data = response.json()
    assert 'predicted_price' in data
    assert data['model_version'] == model_loader.model_version
    datetime.fromisoformat(data['timestamp'])


def test_reload_model() -> None:
    original_version = model_loader.model_version
    model_loader.model_version = "temp"
    model_loader.model_features = []
    model_loader.model = None

    response = client.post('/reload-model', params={"version": original_version})
    assert response.status_code == 200
    assert model_loader.model is not None
    assert model_loader.model_version == original_version
    assert model_loader.model_features != []


def test_metrics_and_health_and_reload():
    resp = client.get("/metrics")
    assert resp.status_code == 200
    # content contains prometheus metric name
    assert b"app_request_count" in resp.content

    resp = client.get("/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert "uptime_seconds" in payload

    resp = client.post("/reload-model", params={"version": model_loader.model_version})
    assert resp.status_code == 200
    assert "model_version" in resp.json()

def test_predict_bad_zipcode_returns_400():
    sample = _sample_row()
    sample["zipcode"] = "00000"  # zipcode que não existe
    resp = client.post("/predict", json=sample)
    assert resp.status_code == 400