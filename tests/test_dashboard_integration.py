"""Integration tests covering dashboard-triggered workflows."""

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.training.train_model import train_model, save_artifacts
from src.api import model_loader

client = TestClient(app)


def test_dataset_upload_prediction() -> None:
    df = pd.read_csv('data/future_unseen_examples.csv', dtype={'zipcode': str}).head(5)
    results = []
    for _, row in df.iterrows():
        response = client.post('/predict', json=row.to_dict())
        assert response.status_code == 200
        results.append(response.json()['predicted_price'])
    assert len(results) == len(df)


def test_retrain_via_dashboard_and_mlflow_logging() -> None:
    tracking_dir = Path('mlruns/0')
    before_runs = len(list(tracking_dir.glob('*/'))) if tracking_dir.exists() else 0

    model, metrics, features, feature_stats = train_model(quick_mode=True, n_estimators=10, cv_folds=2)
    save_artifacts(model, features, feature_stats)

    reload_resp = client.post('/reload-model', params={"version": model_loader.model_version})
    assert reload_resp.status_code == 200

    sample = pd.read_csv('data/future_unseen_examples.csv', dtype={'zipcode': str}).iloc[0].to_dict()
    pred_resp = client.post('/predict', json=sample)
    assert pred_resp.status_code == 200
    assert 'predicted_price' in pred_resp.json()

    after_runs = len(list(tracking_dir.glob('*/'))) if tracking_dir.exists() else 0
    assert after_runs == before_runs + 1
