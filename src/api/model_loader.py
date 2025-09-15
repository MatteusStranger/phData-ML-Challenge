"""Utilities for loading the trained model and preparing features."""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Dict

import pandas as pd

MODEL_DIR = Path("model")
DEMOGRAPHICS_PATH = Path("data/zipcode_demographics.csv")

def _artifact_paths(version: str) -> tuple[Path, Path, Path]:
    """Return paths to artefacts for a given model version."""
    base = MODEL_DIR / version
    return (
        base / "model.pkl",
        base / "model_features.json",
        base / "feature_stats.json",
    )

model = None
model_features: list[str] = []
model_version = os.getenv("MODEL_VERSION", "v1")
feature_stats: dict = {}


def reload_model(version: str | None = None) -> None:
    """Reload model and feature artefacts from disk.

    Parameters
    ----------
    version:
        Model version identifier, corresponding to a subdirectory under
        ``model/``. When ``None`` uses the current ``model_version`` or the
        ``MODEL_VERSION`` environment variable.
    """
    global model, model_features, model_version, feature_stats

    if version is None:
        version = model_version or os.getenv("MODEL_VERSION", "v1")

    model_path, features_path, stats_path = _artifact_paths(version)

    if not (model_path.exists() and features_path.exists() and stats_path.exists()):
        os.environ["MODEL_VERSION"] = version
        from src.training import train_model

        train_model.main()

    model = pickle.load(open(model_path, "rb"))
    _features_raw = json.load(open(features_path))
    feature_stats = json.load(open(stats_path))
    if isinstance(_features_raw, dict):
        model_features = _features_raw.get("features", [])
        file_version = _features_raw.get("model_version")
    else:
        model_features = _features_raw
        file_version = None
    model_version = file_version or version


demo_df = pd.read_csv(
    DEMOGRAPHICS_PATH,
    usecols=["zipcode", "ppltn_qty", "medn_hshld_incm_amt"],
    dtype={"zipcode": str},
).set_index("zipcode")

# Load default model on module import
reload_model()


def prepare_features(payload: Dict) -> pd.DataFrame:
    """Return a dataframe with the expected feature order for the model.

    Parameters
    ----------
    payload: Dict
        Dictionary representation of the house features received by the API.

    Returns
    -------
    pd.DataFrame
        Dataframe with a single row ordered according to ``model_features``.

    Raises
    ------
    KeyError
        If the provided zipcode does not exist in the demographics data.
    """

    data = payload.copy()
    zipcode = data.get("zipcode")
    if zipcode not in demo_df.index:
        raise KeyError(f"Zipcode {zipcode} not found")
    data.update(demo_df.loc[zipcode].to_dict())
    data.pop("zipcode", None)

    ordered = [data.get(col, feature_stats.get(col, {}).get("median", 0)) for col in model_features]
    return pd.DataFrame([ordered], columns=model_features)
