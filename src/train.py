import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score
)


def main():

    parser = argparse.ArgumentParser(
        description="Train Random Forest Classifier"
    )

    parser.add_argument(
        "--data-dir",
        default=None
    )

    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100
    )

    parser.add_argument(
        "--model-out",
        default="models/model.joblib"
    )

    parser.add_argument(
        "--metrics-out",
        default="models/metrics.json"
    )

    args = parser.parse_args()

    # Find processed dataset folder
    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        possible_dirs = [
            Path("outputs/processed"),
            Path("data/processed")
        ]

        data_dir = next(
            (folder for folder in possible_dirs
             if (folder / "train.csv").is_file()
             and (folder / "test.csv").is_file()),
            None
        )

        if data_dir is None:
            raise FileNotFoundError(
                "Train.csv and test.csv not found. "
                "Run preprocess.py first."
            )

    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"

    # Read datasets
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    # Check target column
    if "target" not in train.columns:
        raise ValueError("Target column missing in train.csv")

    if "target" not in test.columns:
        raise ValueError("Target column missing in test.csv")

    # Separate features and target
    X_train = train.drop(columns=["target"])
    y_train = train["target"]

    X_test = test.drop(columns=["target"])
    y_test = test["target"]

    # Check datasets
    if X_train.empty or X_test.empty:
        raise ValueError("Dataset is empty.")

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train and test columns do not match.")

    if y_train.nunique() < 2:
        raise ValueError("Training data must have at least 2 classes.")

    # Create Random Forest model
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        random_state=42
    )

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Calculate metrics
    metrics = {
        "accuracy": round(
            accuracy_score(y_test, predictions), 4
        ),
        "precision": round(
            precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            ), 4
        ),
        "recall": round(
            recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            ), 4
        )
    }

    # Create folders
    model_path = Path(args.model_out)
    metrics_path = Path(args.metrics_out)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    # Save model
    joblib.dump(model, model_path)

    # Save metrics
    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    # Display output
    print("--------------------------------")
    print("Training completed successfully!")
    print("--------------------------------")
    print("Model saved:", model_path)
    print("Metrics:", metrics)
    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)


if __name__ == "__main__":
    main()