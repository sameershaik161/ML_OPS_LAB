"""Train and compare simple, leakage-safe traffic classification pipelines."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "set3_traffic_congestion.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = BASE_DIR / "best_traffic_model.pkl"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
TARGET_COLUMN = "congestion_level"
EXPERIMENT_NAME = "Traffic_Congestion_Classification"


def load_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the CSV without changing its original contents."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    return pd.read_csv(data_path)


def prepare_features(data: pd.DataFrame, target_column: str = TARGET_COLUMN) -> tuple[pd.DataFrame, pd.Series]:
    """Drop duplicate rows and missing targets, then separate X and y."""
    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' was not found in {list(data.columns)}")
    cleaned = data.drop_duplicates().dropna(subset=[target_column]).copy()
    if cleaned.empty:
        raise ValueError("No rows remain after removing duplicates and missing targets.")
    features = cleaned.drop(columns=[target_column])
    if features.shape[1] == 0:
        raise ValueError("The dataset must contain at least one feature column.")
    return features, cleaned[target_column]


def build_pipeline(X: pd.DataFrame, model: Any) -> Pipeline:
    """Build preprocessing and estimator as one pipeline to prevent leakage."""
    numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [column for column in X.columns if column not in numeric_columns]
    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_columns))
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([("preprocessor", preprocessor), ("classifier", model)])


def split_data(X: pd.DataFrame, y: pd.Series, random_state: int = 42):
    """Make an 80/20 split and stratify if every class can be represented."""
    counts = y.value_counts()
    stratify = y if len(counts) > 1 and counts.min() >= 2 else None
    try:
        return train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=stratify)
    except ValueError:
        return train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=None)


def create_models(X: pd.DataFrame) -> dict[str, Pipeline]:
    """Create the two requested classifiers with class-imbalance weighting."""
    return {
        "Logistic Regression": build_pipeline(
            X, LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        ),
        "Random Forest": build_pipeline(
            X, RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
        ),
    }


def fit_models(X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, Pipeline]:
    """Fit each complete preprocessing/classification pipeline."""
    fitted = create_models(X_train)
    for model in fitted.values():
        model.fit(X_train, y_train)
    return fitted


def _log_mlflow_run(name: str, model: Pipeline, scores: dict[str, float],
                    matrix_path: Path, params: dict[str, Any]) -> None:
    """Log one model run and its artifacts to the local MLflow experiment."""
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics(scores)
        mlflow.log_artifact(str(matrix_path))
        # This is our own locally trained model; pickle avoids skops' newer
        # default type-audit rejection for NumPy dtype objects in this pipeline.
        mlflow.sklearn.log_model(model, artifact_path="model", serialization_format="pickle")


def evaluate_models(models: dict[str, Pipeline], X_test: pd.DataFrame, y_test: pd.Series,
                    *, log_mlflow: bool = True) -> tuple[dict[str, dict[str, Any]], str]:
    """Evaluate models, save reports/plots, and return the best model name."""
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    if log_mlflow:
        mlflow.set_experiment(EXPERIMENT_NAME)
    labels = sorted(pd.Series(y_test).astype(str).unique().tolist())
    results: dict[str, dict[str, Any]] = {}
    for name, model in models.items():
        predictions = model.predict(X_test)
        scores = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "macro_precision": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        }
        matrix = confusion_matrix(y_test, predictions, labels=labels)
        safe_name = name.lower().replace(" ", "_")
        matrix_path = ARTIFACTS_DIR / f"confusion_matrix_{safe_name}.png"
        plt.figure(figsize=(6, 5))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.tight_layout()
        plt.savefig(matrix_path, dpi=150)
        plt.close()
        report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
        params = model.named_steps["classifier"].get_params(deep=False)
        results[name] = {"metrics": scores, "classification_report": report,
                         "confusion_matrix": matrix.tolist(), "labels": labels}
        if log_mlflow:
            _log_mlflow_run(name, model, scores, matrix_path, params)

    best_name = max(results, key=lambda model_name: results[model_name]["metrics"]["macro_f1"])
    return results, best_name


def save_results(models: dict[str, Pipeline], results: dict[str, dict[str, Any]], best_name: str,
                 X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame) -> None:
    """Persist best pipeline, comparison CSV, metrics, and API metadata."""
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    best_model = models[best_name]
    joblib.dump(best_model, MODEL_PATH)
    comparison_rows = [{"model": name, **item["metrics"]} for name, item in results.items()]
    pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=False).to_csv(
        ARTIFACTS_DIR / "model_comparison.csv", index=False
    )
    metrics_payload = {
        "best_model": best_name,
        "target_column": TARGET_COLUMN,
        "training_rows": int(len(X) - len(X_test)),
        "testing_rows": int(len(X_test)),
        "models": results,
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    sample_request: dict[str, Any] = {}
    for column in X.columns:
        value = X[column].dropna().iloc[0] if X[column].notna().any() else 0
        if isinstance(value, np.generic):
            value = value.item()
        sample_request[column] = value
    metadata = {
        "feature_names": X.columns.tolist(),
        "numeric_features": numeric_columns,
        "categorical_features": [column for column in X.columns if column not in numeric_columns],
        "target_column": TARGET_COLUMN,
        "classes": sorted(pd.Series(y).astype(str).unique().tolist()),
        "best_model": best_name,
        "sample_request": sample_request,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def run_training(data: pd.DataFrame | None = None, *, log_mlflow: bool = True) -> dict[str, Any]:
    """Run split, fit, evaluate, persist artifacts; shared by CLI and Prefect."""
    source = load_dataset() if data is None else data
    X, y = prepare_features(source)
    X_train, X_test, y_train, y_test = split_data(X, y)
    models = fit_models(X_train, y_train)
    results, best_name = evaluate_models(models, X_test, y_test, log_mlflow=log_mlflow)
    save_results(models, results, best_name, X, y, X_test)
    return {"models": models, "results": results, "best_model": best_name,
            "X_test": X_test, "y_test": y_test, "feature_names": X.columns.tolist()}


def main() -> None:
    outcome = run_training()
    print("\nModel comparison:")
    print(pd.read_csv(ARTIFACTS_DIR / "model_comparison.csv").to_string(index=False))
    print(f"\nSelected model: {outcome['best_model']}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved evaluation metrics: {ARTIFACTS_DIR / 'metrics.json'}")
    print(f"Saved model metadata: {METADATA_PATH}")


if __name__ == "__main__":
    main()
