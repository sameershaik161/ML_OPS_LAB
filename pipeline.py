"""A small Prefect flow that reuses the functions in train.py."""
from __future__ import annotations

import pandas as pd
from prefect import flow, task

from train import (evaluate_models, fit_models, load_dataset, prepare_features,
                   save_results, split_data)


@task(name="load_data")
def load_data() -> pd.DataFrame:
    """Load the source CSV."""
    return load_dataset()


@task(name="preprocess_data")
def preprocess_data(data: pd.DataFrame) -> dict:
    """Remove duplicates/missing targets, identify columns, and split the data."""
    X, y = prepare_features(data)
    X_train, X_test, y_train, y_test = split_data(X, y)
    return {"X": X, "y": y, "X_train": X_train, "X_test": X_test,
            "y_train": y_train, "y_test": y_test}


@task(name="train_model")
def train_model(prepared: dict) -> dict:
    """Fit both preprocessed classifier pipelines."""
    return fit_models(prepared["X_train"], prepared["y_train"])


@task(name="evaluate_model")
def evaluate_model(models: dict, prepared: dict) -> dict:
    """Evaluate, track, and save model artifacts."""
    results, best_name = evaluate_models(models, prepared["X_test"], prepared["y_test"])
    save_results(models, results, best_name, prepared["X"], prepared["y"], prepared["X_test"])
    return {"best_model": best_name, "results": results}


@flow(name="traffic-congestion-mlops-pipeline", log_prints=True)
def traffic_congestion_pipeline() -> dict:
    """Run the four experiment tasks in order."""
    data = load_data()
    prepared = preprocess_data(data)
    models = train_model(prepared)
    result = evaluate_model(models, prepared)
    print(f"Pipeline finished. Best model: {result['best_model']}")
    return result


if __name__ == "__main__":
    traffic_congestion_pipeline()
