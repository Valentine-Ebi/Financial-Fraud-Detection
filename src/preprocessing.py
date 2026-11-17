
import numpy as np
import pandas as pd

from .config import (
    NUMERIC_FEATURES,
    TRANSACTION_TYPES
)


def validate_transactions(transactions):
    """
    Validate raw transaction data before model inference.

    Returns:
        pd.DataFrame: Validated transaction data containing
        only the required model input columns.
    """

    if not isinstance(transactions, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if transactions.empty:
        raise ValueError(
            "Input transaction data is empty."
        )

    required_input_columns = NUMERIC_FEATURES + ["type"]

    missing_columns = [
        column for column in required_input_columns
        if column not in transactions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data = transactions[required_input_columns].copy()

    if data.isnull().any().any():
        raise ValueError(
            "Input data contains missing values."
        )

    # Validate transaction types
    unknown_types = (
        set(data["type"].unique()) - set(TRANSACTION_TYPES)
    )

    if unknown_types:
        raise ValueError(
            f"Unsupported transaction types: {sorted(unknown_types)}"
        )

    # Validate numerical columns
    for column in NUMERIC_FEATURES:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    numeric_values = data[NUMERIC_FEATURES].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "Input contains invalid or infinite numerical values."
        )

    if (numeric_values < 0).any():
        raise ValueError(
            "Step, amount and balance values cannot be negative."
        )

    return data
