
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import validate_transactions
from src.predict import load_model_bundle, predict_fraud


# --------------------------------------------------
# Sample transactions
# --------------------------------------------------

@pytest.fixture
def valid_transactions():
    return pd.DataFrame({
        "step": [100, 200, 300],
        "amount": [5000.0, 150000.0, 25000.0],
        "oldbalanceOrg": [10000.0, 200000.0, 50000.0],
        "oldbalanceDest": [0.0, 50000.0, 10000.0],
        "type": ["PAYMENT", "TRANSFER", "CASH_OUT"]
    })


@pytest.fixture(scope="session")
def model_bundle():
    return load_model_bundle()


# --------------------------------------------------
# Input validation tests
# --------------------------------------------------

def test_valid_transactions_are_accepted(valid_transactions):
    validated = validate_transactions(valid_transactions)

    assert isinstance(validated, pd.DataFrame)
    assert len(validated) == len(valid_transactions)


def test_extra_columns_are_removed(valid_transactions):
    valid_transactions["extra_column"] = "unnecessary"

    validated = validate_transactions(valid_transactions)

    assert "extra_column" not in validated.columns


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        validate_transactions(pd.DataFrame())


def test_missing_required_column_is_rejected(valid_transactions):
    transactions = valid_transactions.drop(columns=["amount"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_transactions(transactions)


def test_missing_values_are_rejected(valid_transactions):
    transactions = valid_transactions.copy()
    transactions.loc[0, "amount"] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        validate_transactions(transactions)


def test_unsupported_transaction_type_is_rejected(valid_transactions):
    transactions = valid_transactions.copy()
    transactions.loc[0, "type"] = "INVALID_TYPE"

    with pytest.raises(ValueError, match="Unsupported transaction types"):
        validate_transactions(transactions)


def test_non_numeric_amount_is_rejected(valid_transactions):
    transactions = valid_transactions.copy()

    transactions["amount"] = transactions["amount"].astype(object)
    transactions.loc[0, "amount"] = "invalid_amount"

    with pytest.raises(ValueError, match="invalid or infinite"):
        validate_transactions(transactions)


def test_infinite_values_are_rejected(valid_transactions):
    transactions = valid_transactions.copy()
    transactions.loc[0, "amount"] = np.inf

    with pytest.raises(ValueError, match="invalid or infinite"):
        validate_transactions(transactions)


def test_negative_amount_is_rejected(valid_transactions):
    transactions = valid_transactions.copy()
    transactions.loc[0, "amount"] = -100

    with pytest.raises(ValueError, match="cannot be negative"):
        validate_transactions(transactions)


def test_negative_balance_is_rejected(valid_transactions):
    transactions = valid_transactions.copy()
    transactions.loc[0, "oldbalanceOrg"] = -100

    with pytest.raises(ValueError, match="cannot be negative"):
        validate_transactions(transactions)


def test_non_dataframe_input_is_rejected():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        validate_transactions([{"amount": 100}])


# --------------------------------------------------
# Saved model tests
# --------------------------------------------------

def test_saved_model_bundle_loads(model_bundle):
    assert isinstance(model_bundle, dict)

    assert "pipeline" in model_bundle
    assert "threshold" in model_bundle
    assert "feature_names" in model_bundle


def test_model_threshold_is_099(model_bundle):
    assert model_bundle["threshold"] == pytest.approx(0.99)


def test_model_has_nine_features(model_bundle):
    assert len(model_bundle["feature_names"]) == 9


# --------------------------------------------------
# Prediction tests
# --------------------------------------------------

def test_prediction_returns_expected_columns(
    valid_transactions,
    model_bundle
):
    results = predict_fraud(
        valid_transactions,
        model_bundle
    )

    expected_columns = [
        "fraud_probability",
        "predicted_fraud",
        "prediction"
    ]

    for column in expected_columns:
        assert column in results.columns


def test_prediction_returns_one_result_per_transaction(
    valid_transactions,
    model_bundle
):
    results = predict_fraud(
        valid_transactions,
        model_bundle
    )

    assert len(results) == len(valid_transactions)


def test_fraud_probabilities_are_valid(
    valid_transactions,
    model_bundle
):
    results = predict_fraud(
        valid_transactions,
        model_bundle
    )

    probabilities = results["fraud_probability"]

    assert probabilities.notna().all()
    assert np.isfinite(probabilities).all()
    assert probabilities.between(0, 1).all()


def test_predictions_follow_decision_threshold(
    valid_transactions,
    model_bundle
):
    results = predict_fraud(
        valid_transactions,
        model_bundle
    )

    expected_predictions = (
        results["fraud_probability"]
        >= model_bundle["threshold"]
    ).astype("uint8")

    np.testing.assert_array_equal(
        results["predicted_fraud"],
        expected_predictions
    )


def test_prediction_labels_match_binary_predictions(
    valid_transactions,
    model_bundle
):
    results = predict_fraud(
        valid_transactions,
        model_bundle
    )

    expected_labels = results["predicted_fraud"].map({
        0: "Legitimate",
        1: "Fraud"
    })

    pd.testing.assert_series_equal(
        results["prediction"],
        expected_labels,
        check_names=False
    )


def test_repeated_predictions_are_consistent(
    valid_transactions,
    model_bundle
):
    first_result = predict_fraud(
        valid_transactions,
        model_bundle
    )

    second_result = predict_fraud(
        valid_transactions,
        model_bundle
    )

    np.testing.assert_allclose(
        first_result["fraud_probability"],
        second_result["fraud_probability"]
    )

    np.testing.assert_array_equal(
        first_result["predicted_fraud"],
        second_result["predicted_fraud"]
    )
