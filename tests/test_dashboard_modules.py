import pandas as pd
import pytest

from src import batch_predict
from src.investigation import filter_prediction_report
from src.report_manager import (
    delete_generated_report,
    list_generated_reports,
)


@pytest.fixture
def sample_predictions(tmp_path):
    """Create a small synthetic prediction report."""

    data = pd.DataFrame({
        "step": [1, 2, 3, 4, 5],
        "type": [
            "TRANSFER",
            "CASH_OUT",
            "PAYMENT",
            "TRANSFER",
            "CASH_IN",
        ],
        "amount": [
            1000.0,
            2000.0,
            500.0,
            5000.0,
            300.0,
        ],
        "oldbalanceOrg": [
            5000.0, 6000.0, 2000.0, 7000.0, 3000.0
        ],
        "oldbalanceDest": [
            0.0, 100.0, 0.0, 0.0, 500.0
        ],
        "fraud_probability": [
            0.999,
            0.995,
            0.001,
            0.200,
            0.010,
        ],
        "predicted_fraud": [1, 1, 0, 0, 0],
        "prediction": [
            "Fraud",
            "Fraud",
            "Legitimate",
            "Legitimate",
            "Legitimate",
        ],
    })

    path = tmp_path / "predictions.csv"
    data.to_csv(path, index=False)

    return path


def test_investigation_filters_flagged_transactions(
    sample_predictions, tmp_path
):
    result = filter_prediction_report(
        input_path=sample_predictions,
        output_path=tmp_path / "filtered.csv",
        classification="Flagged",
        min_probability=0.99,
        chunk_size=2,
    )

    assert result["scanned_transactions"] == 5
    assert result["matched_transactions"] == 2
    assert result["matched_amount"] == pytest.approx(3000.0)


def test_investigation_filters_transaction_type(
    sample_predictions, tmp_path
):
    result = filter_prediction_report(
        input_path=sample_predictions,
        output_path=tmp_path / "transfers.csv",
        transaction_type="TRANSFER",
        chunk_size=2,
    )

    assert result["matched_transactions"] == 2
    assert result["matched_amount"] == pytest.approx(6000.0)


def test_investigation_amount_filter(
    sample_predictions, tmp_path
):
    result = filter_prediction_report(
        input_path=sample_predictions,
        output_path=tmp_path / "amount_filter.csv",
        min_amount=1000,
        max_amount=2000,
        chunk_size=2,
    )

    assert result["matched_transactions"] == 2


def test_investigation_handles_no_matches(
    sample_predictions, tmp_path
):
    output = tmp_path / "empty.csv"

    result = filter_prediction_report(
        input_path=sample_predictions,
        output_path=output,
        transaction_type="DEBIT",
        classification="Flagged",
        chunk_size=2,
    )

    assert result["matched_transactions"] == 0
    assert result["preview"].empty
    assert output.is_file()
    assert pd.read_csv(output).empty


def test_investigation_rejects_invalid_probability(
    sample_predictions, tmp_path
):
    with pytest.raises(ValueError):
        filter_prediction_report(
            input_path=sample_predictions,
            output_path=tmp_path / "invalid.csv",
            min_probability=1.5,
        )


def test_batch_processing_aggregates_correctly(
    tmp_path, monkeypatch
):
    transactions = pd.DataFrame({
        "step": [1, 2, 3, 4],
        "type": [
            "TRANSFER", "PAYMENT",
            "CASH_OUT", "TRANSFER"
        ],
        "amount": [1000.0, 200.0, 500.0, 3000.0],
        "oldbalanceOrg": [5000.0] * 4,
        "oldbalanceDest": [0.0] * 4,
    })

    input_path = tmp_path / "transactions.csv"
    output_path = tmp_path / "batch_results.csv"
    transactions.to_csv(input_path, index=False)

    monkeypatch.setattr(
        batch_predict,
        "load_model_bundle",
        lambda: {"threshold": 0.99},
    )

    def fake_predict(chunk, model_bundle):
        output = chunk.copy()

        output["fraud_probability"] = [
            0.999 if transaction_type == "TRANSFER"
            else 0.001
            for transaction_type in output["type"]
        ]

        output["predicted_fraud"] = (
            output["fraud_probability"] >=
            model_bundle["threshold"]
        ).astype(int)

        output["prediction"] = output[
            "predicted_fraud"
        ].map({1: "Fraud", 0: "Legitimate"})

        return output

    monkeypatch.setattr(
        batch_predict,
        "predict_fraud",
        fake_predict,
    )

    result = batch_predict.process_large_csv(
        input_path=input_path,
        output_path=output_path,
        chunk_size=2,
    )

    assert result["total_transactions"] == 4
    assert result["flagged_transactions"] == 2
    assert result["flagged_rate"] == pytest.approx(50.0)
    assert result["flagged_amount"] == pytest.approx(4000.0)
    assert result["average_flagged_amount"] == pytest.approx(2000.0)
    assert result["average_legitimate_amount"] == pytest.approx(350.0)

    assert sum(
        row["Legitimate"] + row["Flagged"]
        for row in result["amount_distribution"]
    ) == 4

    assert sum(
        row["Transactions"]
        for row in result["probability_distribution"]
    ) == 4

    assert len(pd.read_csv(output_path)) == 4


def test_report_listing(tmp_path):
    report = tmp_path / "fraud_predictions_123456abcdef.csv"
    report.write_text("amount\n1000\n", encoding="utf-8")

    inventory = list_generated_reports(tmp_path)

    assert len(inventory) == 1
    assert inventory.iloc[0]["Report Type"] == "Prediction"


def test_report_deletion_requires_confirmation(tmp_path):
    filename = "investigation_123456abcdef.csv"
    report = tmp_path / filename
    report.write_text("amount\n1000\n", encoding="utf-8")

    with pytest.raises(PermissionError):
        delete_generated_report(
            tmp_path,
            filename,
            confirmed=False,
        )

    assert report.exists()


def test_active_report_cannot_be_deleted(tmp_path):
    filename = "investigation_123456abcdef.csv"
    report = tmp_path / filename
    report.write_text("amount\n1000\n", encoding="utf-8")

    with pytest.raises(PermissionError):
        delete_generated_report(
            tmp_path,
            filename,
            active_reports=[report],
            confirmed=True,
        )

    assert report.exists()


def test_unsafe_report_path_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        delete_generated_report(
            tmp_path,
            "../Models/model.joblib",
            confirmed=True,
        )


def test_confirmed_report_deletion(tmp_path):
    filename = "investigation_123456abcdef.csv"
    report = tmp_path / filename
    report.write_text("amount\n1000\n", encoding="utf-8")

    result = delete_generated_report(
        tmp_path,
        filename,
        confirmed=True,
    )

    assert result["deleted"] is True
    assert not report.exists()
