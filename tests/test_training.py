"""Tests for the model training and artifact generation."""

import json
import pickle
import pathlib
from types import SimpleNamespace
from sklearn.pipeline import Pipeline
from src.training import train_model as tm
import pandas as pd

def test_save_artifacts_writes_files(tmp_path):
    # monkeypatch MODEL_DIR to tmp
    tm.MODEL_DIR = pathlib.Path(tmp_path)
    dummy_model = Pipeline([])  # objeto serializável
    features = ["a", "b"]
    stats = {"a": {"mean": 1, "median": 1}, "b": {"mean": 2, "median": 2}}
    tm.save_artifacts(dummy_model, features, stats, version="v1")
    version_dir = tm.MODEL_DIR / "v1"
    assert (version_dir / "model.pkl").exists()
    assert (version_dir / "model_features.json").exists()
    assert (version_dir / "feature_stats.json").exists()

def test_train_model_with_progress_and_mock_data(monkeypatch):
    calls = []
    def progress(n): calls.append(n)

    # substituir load_and_merge_data e preprocess_data por versões pequenas
    df = pd.DataFrame({"a":[1,2,3,4,5], "target":[1,2,3,4,5]})
    monkeypatch.setattr(tm, "load_and_merge_data", lambda: df)
    def fake_preprocess(df_in):
        X = df_in[["a"]]
        y = df_in["target"]
        return X, y
    monkeypatch.setattr(tm, "preprocess_data", fake_preprocess)

    # mock mlflow.start_run para não depender de servidor
    class DummyRun:
        def __enter__(self): return None
        def __exit__(self, exc_type, exc, tb): return False
    monkeypatch.setattr(tm.mlflow, "start_run", lambda: DummyRun())

    model, metrics, features, feature_stats = tm.train_model(progress_callback=progress, quick_mode=True)
    assert isinstance(metrics, dict)
    assert isinstance(feature_stats, dict)
    # progress callback foi chamado com 0..100 (checa apenas alguns)
    assert 0 in calls and 100 in calls
