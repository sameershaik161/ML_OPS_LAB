"""Simple exploratory data analysis for the traffic congestion dataset."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "set3_traffic_congestion.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def main() -> None:
    """Print dataset checks and save the requested plots."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    target = "congestion_level"
    if target not in data.columns:
        raise ValueError(f"Expected target column '{target}' was not found. Columns: {list(data.columns)}")

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    print("First five records:\n", data.head(), sep="")
    print(f"\nDataset shape: {data.shape}")
    print("\nColumn names and data types:\n", data.dtypes.to_string(), sep="")
    print("\nStatistical summary:\n", data.describe(include="all").to_string(), sep="")
    print("\nMissing values by column:\n", data.isna().sum().to_string(), sep="")
    print(f"\nDuplicate records: {data.duplicated().sum()}")
    print("\nTarget class counts:\n", data[target].value_counts(dropna=False).to_string(), sep="")

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7, 5))
    sns.countplot(data=data, x=target, order=data[target].value_counts().index, color="#3977a8")
    plt.title("Traffic Congestion Level Distribution")
    plt.xlabel("Congestion level")
    plt.ylabel("Number of records")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "congestion_distribution.png", dpi=150)
    plt.close()

    if "vehicle_count" in data.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=data, x=target, y="vehicle_count", color="#76b7b2")
        plt.title("Vehicle Count by Congestion Level")
        plt.xlabel("Congestion level")
        plt.ylabel("Vehicle count")
        plt.tight_layout()
        plt.savefig(ARTIFACTS_DIR / "vehicle_count_by_congestion.png", dpi=150)
        plt.close()
    print(f"\nEDA graphs saved in: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
