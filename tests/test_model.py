"""Basic checks for loading, preprocessing, training, and deployment artifacts."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import train

BASE_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def trained_artifacts():
    data = train.load_dataset()
    outcome = train.run_training(data, log_mlflow=False)
    return data, outcome


def test_dataset_loading(trained_artifacts):
    data, _ = trained_artifacts
    assert not data.empty
    assert "congestion_level" in data.columns
    assert len(data.columns) > 1


def test_preprocessing_identifies_original_features(trained_artifacts):
    data, _ = trained_artifacts
    X, y = train.prepare_features(data)
    assert "congestion_level" not in X.columns
    assert len(X) == len(y)
    assert not y.isna().any()
    pipeline = train.build_pipeline(X, train.create_models(X)["Logistic Regression"].named_steps["classifier"])
    pipeline.fit(X, y)
    assert len(pipeline.predict(X.head(3))) == 3


def test_model_training_and_prediction(trained_artifacts):
    _, outcome = trained_artifacts
    loaded_model = joblib.load(train.MODEL_PATH)
    sample = outcome["X_test"].head(5)
    predictions = loaded_model.predict(sample)
    assert len(predictions) == len(sample)
    assert set(map(str, predictions)).issubset(set(map(str, outcome["y_test"].unique())))


def test_evaluation_metrics_are_valid(trained_artifacts):
    _, outcome = trained_artifacts
    for result in outcome["results"].values():
        for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            value = result["metrics"][metric]
            assert np.isfinite(value)
            assert 0.0 <= value <= 1.0


def test_prediction_api_and_input_validation(trained_artifacts):
    import app

    client = TestClient(app.app)
    metadata = json.loads(train.METADATA_PATH.read_text(encoding="utf-8"))
    response = client.post("/predict", json=metadata["sample_request"])
    assert response.status_code == 200
    assert response.json()["predicted_congestion_level"] in metadata["classes"]
    invalid = client.post("/predict", json={})
    assert invalid.status_code == 422
