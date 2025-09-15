"""FastAPI application exposing the house price prediction model."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime

from fastapi import FastAPI, HTTPException, Request
from starlette.responses import Response
from prometheus_client import Counter, Histogram, CONTENT_TYPE_LATEST, generate_latest

from . import model_loader
from .schemas import (
    HouseFeaturesFull,
    HouseFeaturesMinimal,
    PredictionResponse,
)

logger = logging.getLogger("housing_api")
logging.basicConfig(level=logging.INFO)

REQUEST_COUNT = Counter(
    "app_request_count",
    "Total number of requests",
    ["method", "endpoint", "http_status"],
)

REQUEST_LATENCY = Histogram(
    "app_request_latency_seconds",
    "Latency of requests in seconds",
    ["endpoint"],
)

app = FastAPI(title="Housing Price Prediction API")

# Track start time for uptime reporting
_START_TIME = time.time()


@app.middleware("http")
async def log_and_measure(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    REQUEST_COUNT.labels(
        request.method, request.url.path, response.status_code
    ).inc()
    REQUEST_LATENCY.labels(request.url.path).observe(process_time)
    log_data = {
        "method": request.method,
        "path": request.url.path,
        "status_code": response.status_code,
        "latency_ms": round(process_time * 1000, 2),
    }
    logger.info(json.dumps(log_data))
    return response


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/reload-model")
def reload_model(version: str | None = None) -> dict:
    """Reload the trained model and its features from disk.

    Parameters
    ----------
    version: str | None
        Identifier of the model version to load (e.g. ``"v1"``). When omitted
        the API keeps the currently loaded version.
    """
    model_loader.reload_model(version)
    return {
        "detail": "Model reloaded",
        "model_version": model_loader.model_version,
    }


@app.get("/health")
def health() -> dict:
    """Simple health endpoint returning basic service and model status."""
    uptime_seconds = time.time() - _START_TIME
    return {
        "status": "ok",
        "uptime_seconds": round(uptime_seconds, 2),
        "model_loaded": getattr(model_loader, "model", None) is not None,
        "model_version": getattr(model_loader, "model_version", None),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_full(features: HouseFeaturesFull) -> PredictionResponse:
    """Predict house price receiving all available feature columns."""
    try:
        X = model_loader.prepare_features(features.model_dump())
    except KeyError as exc:  # zipcode not found
        raise HTTPException(status_code=400, detail=str(exc))
    pred = model_loader.model.predict(X)[0]
    return PredictionResponse(
        predicted_price=float(pred),
        model_version=model_loader.model_version,
        timestamp=datetime.utcnow().isoformat(),
    )



@app.post("/predict-minimal", response_model=PredictionResponse)
def predict_minimal(features: HouseFeaturesMinimal) -> PredictionResponse:
    """Predict house price using only the minimal set of features."""
    try:
        X = model_loader.prepare_features(features.model_dump())
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    pred = model_loader.model.predict(X)[0]
    return PredictionResponse(
        predicted_price=float(pred),
        model_version=model_loader.model_version,
        timestamp=datetime.utcnow().isoformat(),
    )
