
import pandas as pd
from pathlib import Path
import joblib


# Locate the project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Define the saved model path
MODEL_PATH = PROJECT_DIR / "Models" / "pre_transaction_xgboost_model.joblib"


def load_model_bundle(model_path=MODEL_PATH):
    """
    Load the saved fraud detection model bundle.

    Returns:
        dict: The saved model and its supporting components.
    """

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model_bundle = joblib.load(model_path)

    return model_bundle


def predict_fraud(transactions, model_bundle):
    """
    Validate new transactions, preprocess them, and predict fraud.

    Parameters:
        transactions (DataFrame): New transaction records.
        model_bundle (dict): Loaded model and preprocessing components.

    Returns:
        DataFrame: Original transactions with fraud probabilities
                   and classifications.
    """

    # Define the required input columns
    required_cols = [
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest"
    ]

    # Check that all required columns are provided
    missing_cols = [
        col for col in required_cols
        if col not in transactions.columns
    ]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Extract the required columns without modifying the original data
    data = transactions[required_cols].copy()

    # Retrieve preprocessing components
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

    # Validate numerical columns
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="raise")

    # Check for missing values
    if data.isnull().any().any():
        raise ValueError("Input data contains missing values.")

    # Encode transaction types using the saved encoder
    encoded_types = encoder.transform(data[["type"]])

    # Convert sparse output to a dense array when necessary
    if hasattr(encoded_types, "toarray"):
        encoded_types = encoded_types.toarray()

    encoded_df = pd.DataFrame(
        encoded_types,
        columns=encoder.get_feature_names_out(["type"]),
        index=data.index
    )

    # Combine numerical and encoded features
    X = pd.concat(
        [data[numeric_cols], encoded_df],
        axis=1
    )

    # Arrange features in the model's expected order
    X = X[model_bundle["feature_names"]]

    # Generate fraud probabilities
    probabilities = model.predict_proba(X)[:, 1]

    # Classify transactions using the saved decision threshold
    predictions = (probabilities >= threshold).astype(int)

    # Prepare the prediction results
    results = transactions.copy()

    results["fraud_probability"] = probabilities
    results["predicted_fraud"] = predictions

    results["prediction"] = results["predicted_fraud"].map({
        0: "Likely Legitimate",
        1: "Potential Fraud"
    })

    return results
