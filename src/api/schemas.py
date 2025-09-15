"""Pydantic schemas for API requests and responses."""
from __future__ import annotations

from pydantic import BaseModel


class HouseFeaturesFull(BaseModel):
    """All feature columns required by the `/predict` endpoint."""
    bedrooms: float
    bathrooms: float
    sqft_living: float
    sqft_lot: float
    floors: float
    waterfront: int
    view: int
    condition: int
    grade: int
    sqft_above: float
    sqft_basement: float
    yr_built: int
    yr_renovated: int
    lat: float
    long: float
    sqft_living15: float
    sqft_lot15: float
    zipcode: str


class HouseFeaturesMinimal(BaseModel):
    """Minimal feature set accepted by the `/predict-minimal` endpoint."""
    bedrooms: float
    bathrooms: float
    sqft_living: float
    sqft_lot: float
    floors: float
    sqft_above: float
    sqft_basement: float
    zipcode: str


class PredictionResponse(BaseModel):
    """Response returned by prediction endpoints."""
    predicted_price: float
    model_version: str
    timestamp: str
