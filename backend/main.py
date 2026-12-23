"""Member 1 valuation API. Model artifacts are supplied through AUTOSENSE_ASSETS."""
import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from backend.data_support import comparable_support
from backend.ml_services import (
    FEATURES, TreeExplanation, encode_vehicle, evaluate_asking_price, price_interval, read_calibration,
)

ROOT = Path(os.environ.get("AUTOSENSE_ASSETS", Path(__file__).resolve().parents[1]))
MODEL = ROOT / "models" / "random_forest_model.pkl"
DATA = ROOT / "data" / "processed" / "pakwheels_training.csv"
CALIBRATION = ROOT / "models" / "random_forest_calibration.json"
app = FastAPI(title="AUTOSENSE Valuation API", version="1.0.0")


class Vehicle(BaseModel):
    city: str
    assembly: str
    body: str
    make: str
    model: str
    year: int = Field(ge=1900, le=2026)
    engine: int = Field(gt=0, le=8000)
    transmission: str
    fuel: str
    color: str
    registered: str
    mileage: int = Field(ge=0, lt=900000)


class AskingPrice(BaseModel):
    car: Vehicle
    asking_price: float = Field(gt=0, allow_inf_nan=False)


@lru_cache(maxsize=1)
def runtime():
    if not MODEL.exists() or not DATA.exists():
        raise HTTPException(503, "Model or dataset missing. Set AUTOSENSE_ASSETS to the prepared project folder.")
    artifact = joblib.load(MODEL)
    listings = pd.read_csv(DATA)
    for column in ("year", "engine", "mileage", "price"):
        listings[column] = pd.to_numeric(listings[column], errors="coerce")
    listings = listings.dropna(subset=["price"])
    return artifact["model"], artifact["feature_columns"], listings


@lru_cache(maxsize=1)
def explanation_service():
    model, columns, _ = runtime()
    return TreeExplanation(model, columns)


def prepare(car):
    model, columns, listings = runtime()
    for field in ("city", "assembly", "body", "make", "transmission", "fuel", "color", "registered"):
        if car[field] not in set(listings[field].dropna().astype(str)):
            raise HTTPException(400, f"Unknown {field}: {car[field]}")
    matching = listings[(listings["make"] == car["make"]) & (listings["model"] == car["model"])]
    if matching.empty:
        raise HTTPException(400, "Model does not match the selected make.")
    return model, columns, listings, encode_vehicle(car, columns)


def valuation(car):
    model, _, listings, encoded = prepare(car)
    price = max(0, round(float(model.predict(encoded)[0])))
    calibration = read_calibration(str(CALIBRATION), str(MODEL))
    interval = price_interval(price, calibration["log_radius"]) if calibration and price > 0 else None
    return {"predicted_price": price, "formatted_price": f"Rs. {price:,}", "currency": "PKR",
            "model_used": "Random Forest", "interval": interval,
            "interval_coverage_target": calibration["coverage_target"] if calibration else None,
            "data_support": comparable_support(listings, car)}


@app.get("/api/health")
def health():
    return {"project": "AUTOSENSE", "assets_available": MODEL.exists() and DATA.exists()}


@app.get("/api/options")
def options(make: str | None = Query(None)):
    _, _, listings = runtime()
    result = {field: sorted(listings[field].dropna().astype(str).unique().tolist())
              for field in ("city", "assembly", "body", "make", "transmission", "fuel", "color", "registered")}
    subset = listings[listings["make"] == make] if make else listings
    result["model"] = sorted(subset["model"].dropna().astype(str).unique().tolist())
    return result


@app.post("/api/predict")
def predict(car: Vehicle):
    return valuation(car.model_dump())


@app.post("/api/explain")
def explain(car: Vehicle):
    details = car.model_dump()
    result = valuation(details)
    _, _, _, encoded = prepare(details)
    try:
        explanation = explanation_service().explain(encoded)
    except ImportError as exc:
        raise HTTPException(503, "Install SHAP to enable explanations.") from exc
    return {**result, **explanation}


@app.post("/api/evaluate")
def evaluate(request: AskingPrice):
    result = valuation(request.car.model_dump())
    return evaluate_asking_price(request.asking_price, result["predicted_price"], result["interval"])
