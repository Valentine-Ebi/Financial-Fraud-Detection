"""Load, split, and encode PaySim data for the presentation notebooks."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import MODEL_FEATURES, NUMERIC_FEATURES, RAW_DATA_PATH, TRANSACTION_TYPES


def load_eda_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the original eleven columns for the established EDA figures."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    data = pd.read_csv(
        path,
        dtype={
            "step": "float32",
            "type": "category",
            "amount": "float32",
            "nameOrig": "string",
            "oldbalanceOrg": "float32",
            "newbalanceOrig": "float32",
            "nameDest": "string",
            "oldbalanceDest": "float32",
            "newbalanceDest": "float32",
            "isFraud": "float32",
            "isFlaggedFraud": "float32",
        },
        low_memory=False,
    )
    data = data.dropna(subset=["isFraud"]).copy()
    if data.empty or not data["isFraud"].isin((0, 1)).all():
        raise ValueError("The fraud label must contain only 0 and 1.")
    data["isFraud"] = data["isFraud"].astype("uint8")
    return data


def load_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read only the columns needed for exploration and modelling."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    columns = NUMERIC_FEATURES + ["type", "isFraud"]
    data = pd.read_csv(
        path,
        usecols=columns,
        dtype={
            "step": "int32",
            "amount": "float32",
            "oldbalanceOrg": "float32",
            "oldbalanceDest": "float32",
            "type": "category",
            "isFraud": "float32",
        },
        low_memory=False,
    )
    data = data.dropna(subset=["isFraud"]).copy()
    if data.empty or not data["isFraud"].isin((0, 1)).all():
        raise ValueError("The fraud label must contain only 0 and 1.")
    if data[columns].isna().any().any():
        raise ValueError("Model inputs contain missing values.")
    if not set(data["type"]).issubset(TRANSACTION_TYPES):
        raise ValueError("An unexpected transaction type was found.")
    for column in NUMERIC_FEATURES:
        data[column] = pd.to_numeric(data[column], errors="raise")
    values = data[NUMERIC_FEATURES].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Model inputs must be finite and nonnegative.")
    data["isFraud"] = data["isFraud"].astype("uint8")
    return data


def chronological_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assign entire transaction steps to 70/15/15 train/validation/test periods."""
    steps = np.sort(data["step"].unique())
    train_end = int(len(steps) * 0.70)
    validation_end = int(len(steps) * 0.85)
    if not (0 < train_end < validation_end < len(steps)):
        raise ValueError("There are too few distinct transaction steps to split.")
    train = data.loc[data["step"] <= steps[train_end - 1]].copy()
    validation = data.loc[
        (data["step"] >= steps[train_end])
        & (data["step"] <= steps[validation_end - 1])
    ].copy()
    test = data.loc[data["step"] >= steps[validation_end]].copy()
    if not train["step"].max() < validation["step"].min() < test["step"].min():
        raise ValueError("Chronological periods overlap.")
    for name, part in (("train", train), ("validation", validation)):
        if part["isFraud"].nunique() != 2:
            raise ValueError(f"The {name} period must contain both classes.")
    return train, validation, test


def model_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build the nine pre-transaction inputs in a fixed order."""
    features = data[NUMERIC_FEATURES].copy()
    for transaction_type in TRANSACTION_TYPES:
        features[f"type_{transaction_type}"] = (data["type"] == transaction_type).astype("uint8")
    features = features[MODEL_FEATURES].astype("float32")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Encoded features contain invalid values.")
    return features
