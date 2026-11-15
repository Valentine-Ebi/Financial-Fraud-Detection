
import pandas as pd
import numpy as np
from pathlib import Path
import joblib


# Locate the project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Define the saved model path
MODEL_PATH = PROJECT_DIR / "Models" / "pre_transaction_xgboost_model.joblib"


def load_model_bundle(model_path=MODEL_PATH):
    """
    Load the saved fraud detection model bundle.
    """

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)


def predict_fraud(transactions, model_bundle):
    """
    Validate new transactions, preprocess them, and predict fraud.

    Returns:
        DataFrame: Original transactions with fraud probabilities
                   and classifications.
    """

    required_cols = [
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest"
    ]

    # Check required columns
    missing_cols = [
        col for col in required_cols
        if col not in transactions.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}"
        )

    # Extract required columns
    data = transactions[required_cols].copy()

    # Check missing values
    if data.isnull().any().any():
        raise ValueError("Input data contains missing values.")

    # Retrieve saved model components
    encoder = model_bundle["encoder"]
    numeric_cols = model_bundle["numeric_cols"]
    model = model_bundle["model"]
    threshold = model_bundle["threshold"]

    # Validate transaction types
    known_types = encoder.categories_[0]

    unknown_types = set(data["type"].unique()) - set(known_types)

    if unknown_types:
        raise ValueError(
            f"Unsupported transaction types: {sorted(unknown_types)}"
        )

    # Convert numerical columns
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="raise")

    # Check for infinite numerical values
    if not np.isfinite(data[numeric_cols].to_numpy()).all():
        raise ValueError(
            "Input data contains infinite numerical values."
        )

    # Create one-hot encoded transaction type features
    encoded_df = pd.get_dummies(
        data["type"],
        prefix="type",
        dtype="uint8"
    )

    # Combine numerical and categorical features
    X = pd.concat(
        [data[numeric_cols], encoded_df],
        axis=1
    )

    # Align features with the model's expected feature order
    X = X.reindex(
        columns=model_bundle["feature_names"],
        fill_value=0
    )

    # Generate fraud probabilities
    probabilities = model.predict_proba(X)[:, 1]

    # Apply the saved decision threshold
    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Prepare prediction results
    results = transactions.copy()

    results["fraud_probability"] = probabilities
    results["predicted_fraud"] = predictions

    results["prediction"] = results["predicted_fraud"].map({
        0: "Likely Legitimate",
        1: "Potential Fraud"
    })

    return results
