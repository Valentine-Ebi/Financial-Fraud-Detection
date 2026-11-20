from pathlib import Path
import math
import os
import tempfile

import pandas as pd


REQUIRED_REPORT_COLUMNS = [
    "type",
    "amount",
    "fraud_probability",
    "predicted_fraud",
]

VALID_TYPES = {
    "All", "TRANSFER", "CASH_OUT",
    "CASH_IN", "PAYMENT", "DEBIT",
}

VALID_CLASSIFICATIONS = {
    "All", "Flagged", "Legitimate",
}


def filter_prediction_report(
    input_path,
    output_path,
    transaction_type="All",
    classification="All",
    min_amount=0.0,
    max_amount=None,
    min_probability=0.0,
    chunk_size=50000,
    preview_limit=1000,
):
    """Filter saved predictions without loading the full CSV."""

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output must be different.")

    if transaction_type not in VALID_TYPES:
        raise ValueError("Invalid transaction type.")

    if classification not in VALID_CLASSIFICATIONS:
        raise ValueError("Invalid classification.")

    if chunk_size <= 0 or preview_limit < 0:
        raise ValueError("Invalid processing limits.")

    if not math.isfinite(min_amount) or min_amount < 0:
        raise ValueError("Invalid minimum amount.")

    if max_amount is not None:
        if not math.isfinite(max_amount):
            raise ValueError("Invalid maximum amount.")
        if max_amount < min_amount:
            raise ValueError("Maximum amount is below minimum.")

    if not math.isfinite(min_probability):
        raise ValueError("Invalid probability.")

    if not 0 <= min_probability <= 1:
        raise ValueError("Probability must be between 0 and 1.")

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    matched_count = 0
    scanned_count = 0
    matched_amount = 0.0
    preview_parts = []
    preview_rows = 0

    with tempfile.NamedTemporaryFile(
        suffix=".csv",
        dir=output_path.parent,
        delete=False,
    ) as temp:
        temporary_path = Path(temp.name)

    try:
        first_chunk = True

        for chunk in pd.read_csv(
            input_path, chunksize=chunk_size
        ):
            missing = [
                column for column in REQUIRED_REPORT_COLUMNS
                if column not in chunk.columns
            ]

            if missing:
                raise ValueError(
                    "Missing report columns: "
                    + ", ".join(missing)
                )

            scanned_count += len(chunk)

            # Validate numeric values before filtering.
            for column in [
                "amount",
                "fraud_probability",
                "predicted_fraud",
            ]:
                chunk[column] = pd.to_numeric(
                    chunk[column], errors="raise"
                )

            if not all(
                chunk[column].notna().all()
                for column in [
                    "type", "amount",
                    "fraud_probability", "predicted_fraud"
                ]
            ):
                raise ValueError(
                    "Report contains missing filter values."
                )

            mask = pd.Series(
                True, index=chunk.index
            )

            if transaction_type != "All":
                mask &= (
                    chunk["type"] == transaction_type
                )

            if classification == "Flagged":
                mask &= chunk["predicted_fraud"] == 1
            elif classification == "Legitimate":
                mask &= chunk["predicted_fraud"] == 0

            mask &= chunk["amount"] >= min_amount

            if max_amount is not None:
                mask &= chunk["amount"] <= max_amount

            mask &= (
                chunk["fraud_probability"]
                >= min_probability
            )

            filtered = chunk.loc[mask].copy()

            matched_count += len(filtered)
            matched_amount += float(
                filtered["amount"].sum()
            )

            # Store at most preview_limit rows in RAM.
            if preview_rows < preview_limit:
                remaining = preview_limit - preview_rows
                part = filtered.head(remaining)

                if not part.empty:
                    preview_parts.append(part)
                    preview_rows += len(part)

            filtered.to_csv(
                temporary_path,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
            )

            first_chunk = False

        if scanned_count == 0:
            raise ValueError("Prediction report is empty.")

        # Publish the completed filtered report.
        os.replace(temporary_path, output_path)

    finally:
        temporary_path.unlink(missing_ok=True)

    preview = (
        pd.concat(preview_parts, ignore_index=True)
        if preview_parts
        else pd.DataFrame(columns=REQUIRED_REPORT_COLUMNS)
    )

    return {
        "scanned_transactions": scanned_count,
        "matched_transactions": matched_count,
        "matched_amount": matched_amount,
        "preview": preview,
        "output_path": str(output_path),
    }
