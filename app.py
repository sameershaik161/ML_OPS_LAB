"""FastAPI service for the saved traffic congestion classifier."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_traffic_model.pkl"
METADATA_PATH = BASE_DIR / "artifacts" / "model_metadata.json"


def load_deployment_assets():
    """Load the persisted sklearn pipeline and its input schema."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise RuntimeError("Model artifacts are missing. Run train.py before starting the API.")
    return joblib.load(MODEL_PATH), json.loads(METADATA_PATH.read_text(encoding="utf-8"))


model, metadata = load_deployment_assets()
app = FastAPI(title="Traffic Congestion Classifier", version="1.0.0")


@app.get("/")
def home() -> dict[str, str]:
    """Show a short service status message."""
    return {"message": "Traffic Congestion Classification API is running."}


@app.get("/health")
def health() -> dict[str, str]:
    """Report whether the model and metadata loaded."""
    return {"status": "healthy", "model": metadata["best_model"]}


@app.post("/predict")
def predict(payload: dict[str, Any]) -> dict[str, str]:
    """Predict a congestion class from original CSV feature columns."""
    required = metadata["feature_names"]
    missing = [name for name in required if name not in payload]
    extra = [name for name in payload if name not in required]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing required feature(s): {missing}")
    if extra:
        raise HTTPException(status_code=422, detail=f"Unexpected feature(s): {extra}")
    for name in required:
        value = payload[name]
        if value is None or isinstance(value, (dict, list)):
            raise HTTPException(status_code=422, detail=f"Feature '{name}' must have a non-null scalar value")
        if name in metadata["numeric_features"]:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise HTTPException(status_code=422, detail=f"Feature '{name}' must be numeric")
            try:
                is_finite = math.isfinite(float(value))
            except (OverflowError, TypeError, ValueError):
                is_finite = False
            if not is_finite:
                raise HTTPException(status_code=422, detail=f"Feature '{name}' must be finite")
    try:
        input_frame = pd.DataFrame([payload], columns=required)
        predicted_class = model.predict(input_frame)[0]
        return {"predicted_congestion_level": str(predicted_class)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
