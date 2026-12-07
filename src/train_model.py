
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT / "data" / "processed" / "cleaned_transactions_v3.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_FILE = MODEL_DIR / "isolation_forest_pipeline.joblib"
PREDICTIONS_FILE = REPORT_DIR / "ml_predictions_v1.csv"
METRICS_FILE = REPORT_DIR / "ml_metrics_v1.json"


# --------------------------------------------------
# FEATURES
# --------------------------------------------------

NUMERIC_FEATURES = [
    "amount",
    "is_international",
    "transaction_hour"
]

CATEGORICAL_FEATURES = [
    "channel",
    "transaction_type",
    "merchant_category",
    "country",
    "transaction_day",
    "transaction_month"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nBANK OPERATIONS INTELLIGENCE")
    print("PHASE 5 - MACHINE LEARNING")
    print("=" * 60)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print("\nLoading transaction dataset...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    print(f"Records loaded: {len(df)}")

    # Validate required columns
    required_columns = FEATURES + ["anomaly_type"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Ground-truth labels are used ONLY for evaluation.
    # They are not passed into the model.
    y_true = (
        df["anomaly_type"]
        .fillna("Normal")
        .astype(str)
        .str.strip()
        .str.lower()
        .ne("normal")
        .astype(int)
    )

    print("\nSynthetic benchmark labels:")
    print(f"Normal transactions: {(y_true == 0).sum()}")
    print(f"Injected anomalies: {(y_true == 1).sum()}")

    # Select model features
    X = df[FEATURES].copy()

    # Handle numeric and categorical features separately
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
        ]
    )

    # Isolation Forest model
    isolation_forest = IsolationForest(
        n_estimators=300,
        contamination=0.03,
        random_state=42,
        n_jobs=-1
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("isolation_forest", isolation_forest)
        ]
    )

    # Train
    print("\nTraining Isolation Forest...")
    model.fit(X)

    print("Model training completed.")

    # Predictions
    print("\nGenerating anomaly predictions...")

    raw_predictions = model.predict(X)

    # Isolation Forest: -1 = anomaly, 1 = normal
    y_pred = (raw_predictions == -1).astype(int)

    # Higher score means more anomalous
    anomaly_scores = -model.decision_function(X)

    # Risk levels based on relative anomaly scores
    score_ranks = pd.Series(anomaly_scores).rank(method="first")

    risk_levels = pd.qcut(
        score_ranks,
        q=4,
        labels=["Low", "Medium", "High", "Critical"]
    )

    # Evaluation against synthetic labels
    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_true, anomaly_scores
    )

    matrix = confusion_matrix(y_true, y_pred)

    # Save prediction results
    results = df.copy()

    results["anomaly_score"] = anomaly_scores
    results["model_prediction"] = np.where(
        y_pred == 1,
        "Anomaly",
        "Normal"
    )
    results["risk_level"] = risk_levels.astype(str)

    results.to_csv(PREDICTIONS_FILE, index=False)

    # Save model
    joblib.dump(model, MODEL_FILE)

    # Save evaluation metrics
    metrics = {
        "model": "Isolation Forest",
        "dataset": "Synthetic banking transactions",
        "total_records": int(len(df)),
        "synthetic_anomalies": int(y_true.sum()),
        "predicted_anomalies": int(y_pred.sum()),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "confusion_matrix": matrix.tolist(),
        "evaluation_note": (
            "The model was fitted and evaluated on the same synthetic "
            "dataset. These results are an exploratory benchmark, "
            "not an independent test of generalisation or real-world "
            "fraud detection."
        )
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # Display results
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    print(f"Total records: {len(df)}")
    print(f"Actual synthetic anomalies: {y_true.sum()}")
    print(f"Predicted anomalies: {y_pred.sum()}")

    print(f"\nPrecision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nGenerated files:")
    print(f"Model:       {MODEL_FILE}")
    print(f"Predictions: {PREDICTIONS_FILE}")
    print(f"Metrics:     {METRICS_FILE}")

    print("\nPHASE 5 COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
