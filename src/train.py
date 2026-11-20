
import logging
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from xgboost import XGBClassifier

from .config import (
    RAW_DATA_PATH,
    PIPELINE_MODEL_PATH,
    PIPELINE_SETTINGS_PATH,
    NUMERIC_FEATURES,
    TRANSACTION_TYPES,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    TEST_RATIO,
    DECISION_THRESHOLD,
    RANDOM_STATE,
    XGB_PARAMS,
    EVALUATION_METRICS,
    CONFUSION_MATRIX_LABELS
)

from .utils import setup_logger


logger = setup_logger(__name__)


# =====================================================
# 1. LOAD AND VALIDATE DATA
# =====================================================

def load_training_data():
    """Load and validate the raw financial transaction data."""

    if not RAW_DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    required_columns = NUMERIC_FEATURES + [
        "type",
        "isFraud"
    ]

    logger.info("Loading raw dataset...")

    df = pd.read_csv(
        RAW_DATA_PATH,
        usecols=required_columns,
        low_memory=False
    )

    logger.info("Original dataset shape: %s", df.shape)

    # Remove records with missing target values
    df = df.dropna(subset=["isFraud"]).copy()

    # Validate target
    if not df["isFraud"].isin([0, 1]).all():
        raise ValueError(
            "Unexpected values found in isFraud."
        )

    df["isFraud"] = df["isFraud"].astype("uint8")

    # Validate numerical features
    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    if df[NUMERIC_FEATURES].isna().any().any():
        raise ValueError(
            "Missing or invalid numerical values detected."
        )

    numeric_values = df[NUMERIC_FEATURES].to_numpy()

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "Infinite numerical values detected."
        )

    if (numeric_values < 0).any():
        raise ValueError(
            "Negative numerical values detected."
        )

    # Validate transaction categories
    unknown_types = (
        set(df["type"].unique()) - set(TRANSACTION_TYPES)
    )

    if unknown_types:
        raise ValueError(
            f"Unknown transaction types: {unknown_types}"
        )

    logger.info("Clean dataset shape: %s", df.shape)

    logger.info(
        "Fraud distribution: %s",
        df["isFraud"].value_counts().to_dict()
    )

    return df


# =====================================================
# 2. CHRONOLOGICAL DATA SPLITTING
# =====================================================

def chronological_split(df):
    """Split data chronologically to prevent temporal leakage."""

    if not np.isclose(
        TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO,
        1.0
    ):
        raise ValueError(
            "Training, validation and test ratios must sum to 1."
        )

    df = df.sort_values("step").copy()

    steps = np.sort(df["step"].unique())

    train_end = int(len(steps) * TRAIN_RATIO)

    validation_end = int(
        len(steps) * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    train_steps = steps[:train_end]

    validation_steps = steps[
        train_end:validation_end
    ]

    test_steps = steps[validation_end:]

    if not all([
        len(train_steps),
        len(validation_steps),
        len(test_steps)
    ]):
        raise ValueError(
            "One or more chronological splits are empty."
        )

    train_df = df[
        df["step"].isin(train_steps)
    ]

    validation_df = df[
        df["step"].isin(validation_steps)
    ]

    test_df = df[
        df["step"].isin(test_steps)
    ]

    # Verify chronological separation
    assert train_df["step"].max() < validation_df["step"].min()

    assert validation_df["step"].max() < test_df["step"].min()

    X_train = train_df[NUMERIC_FEATURES + ["type"]]
    y_train = train_df["isFraud"]

    X_validation = validation_df[
        NUMERIC_FEATURES + ["type"]
    ]
    y_validation = validation_df["isFraud"]

    X_test = test_df[NUMERIC_FEATURES + ["type"]]
    y_test = test_df["isFraud"]

    # Every split must contain both classes
    for name, target in [
        ("Training", y_train),
        ("Validation", y_validation),
        ("Test", y_test)
    ]:
        if target.nunique() != 2:
            raise ValueError(
                f"{name} split must contain both fraud classes."
            )

    logger.info(
        "Training rows: %s | Steps: %s-%s",
        len(X_train),
        train_steps[0],
        train_steps[-1]
    )

    logger.info(
        "Validation rows: %s | Steps: %s-%s",
        len(X_validation),
        validation_steps[0],
        validation_steps[-1]
    )

    logger.info(
        "Test rows: %s | Steps: %s-%s",
        len(X_test),
        test_steps[0],
        test_steps[-1]
    )

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
        train_steps,
        validation_steps,
        test_steps
    )


# =====================================================
# 3. CREATE PREPROCESSING TRANSFORMER
# =====================================================

def create_preprocessor():
    """Create the Scikit-learn preprocessing transformer."""

    encoder = OneHotEncoder(
        categories=[TRANSACTION_TYPES],
        handle_unknown="error",
        dtype=np.float32,
        sparse_output=False
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES
            ),
            (
                "transaction_type",
                encoder,
                ["type"]
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    return preprocessor


# =====================================================
# 4. TRAIN MODEL PIPELINE
# =====================================================

def train_pipeline(
    X_train,
    y_train,
    X_validation,
    y_validation
):
    """Train the XGBoost classifier using chronological validation."""

    preprocessor = create_preprocessor()

    logger.info("Fitting preprocessing transformer...")

    X_train_processed = preprocessor.fit_transform(
        X_train,
        y_train
    )

    X_validation_processed = preprocessor.transform(
        X_validation
    )

    feature_names = (
        preprocessor.get_feature_names_out().tolist()
    )

    logger.info(
        "Processed features: %s",
        feature_names
    )

    # Calculate class imbalance weight
    fraud_count = int(y_train.sum())

    legitimate_count = len(y_train) - fraud_count

    if fraud_count == 0:
        raise ValueError(
            "No fraud cases found in training data."
        )

    scale_pos_weight = legitimate_count / fraud_count

    # Load centralized model parameters
    model_parameters = XGB_PARAMS.copy()

    model_parameters["scale_pos_weight"] = scale_pos_weight

    classifier = XGBClassifier(**model_parameters)

    logger.info("Training XGBoost classifier...")

    classifier.fit(
        X_train_processed,
        y_train,
        eval_set=[
            (X_validation_processed, y_validation)
        ],
        verbose=50
    )

    # Assemble the fitted components into one pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    logger.info(
        "Best iteration: %s",
        classifier.best_iteration
    )

    return (
        pipeline,
        feature_names,
        scale_pos_weight
    )


# =====================================================
# 5. MODEL EVALUATION
# =====================================================

def evaluate_model(pipeline, X_test, y_test):
    """Evaluate the trained pipeline using configured metrics."""

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= DECISION_THRESHOLD
    ).astype("uint8")

    # Available evaluation functions
    metric_functions = {
        "average_precision": lambda: average_precision_score(
            y_test,
            probabilities
        ),

        "roc_auc": lambda: roc_auc_score(
            y_test,
            probabilities
        ),

        "precision": lambda: precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "recall": lambda: recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "f1": lambda: f1_score(
            y_test,
            predictions,
            zero_division=0
        )
    }

    metrics = {}

    for metric_name in EVALUATION_METRICS:

        if metric_name not in metric_functions:
            raise ValueError(
                f"Unsupported evaluation metric: {metric_name}"
            )

        metrics[f"test_{metric_name}"] = float(
            metric_functions[metric_name]()
        )

    # Confusion matrix
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CONFUSION_MATRIX_LABELS
    )

    tn, fp, fn, tp = matrix.ravel()

    metrics.update({
        "test_true_negatives": int(tn),
        "test_false_alarms": int(fp),
        "test_fraud_missed": int(fn),
        "test_fraud_detected": int(tp)
    })

    logger.info("Test evaluation results:")

    for metric_name, value in metrics.items():
        logger.info("%s: %s", metric_name, value)

    return metrics


# =====================================================
# 6. SAVE MODEL AND SETTINGS
# =====================================================

def save_model(pipeline, settings):
    """Save the trained pipeline and its configuration."""

    joblib.dump(
        pipeline,
        PIPELINE_MODEL_PATH
    )

    joblib.dump(
        settings,
        PIPELINE_SETTINGS_PATH
    )

    logger.info(
        "Pipeline saved to: %s",
        PIPELINE_MODEL_PATH
    )

    logger.info(
        "Settings saved to: %s",
        PIPELINE_SETTINGS_PATH
    )


# =====================================================
# 7. MAIN TRAINING WORKFLOW
# =====================================================

def main():
    """Execute the complete fraud detection training workflow."""

    try:

        # Load data
        df = load_training_data()

        # Split data chronologically
        (
            X_train,
            y_train,
            X_validation,
            y_validation,
            X_test,
            y_test,
            train_steps,
            validation_steps,
            test_steps
        ) = chronological_split(df)

        # Train pipeline
        (
            pipeline,
            feature_names,
            scale_pos_weight
        ) = train_pipeline(
            X_train,
            y_train,
            X_validation,
            y_validation
        )

        # Evaluate using chronological test data
        metrics = evaluate_model(
            pipeline,
            X_test,
            y_test
        )

        # Collect model settings
        settings = {
            "model_type": "XGBoost",
            "evaluation_type": "Chronological Holdout",
            "features": feature_names,
            "feature_count": len(feature_names),
            "threshold": DECISION_THRESHOLD,
            "scale_pos_weight": scale_pos_weight,

            "training_steps": (
                float(train_steps[0]),
                float(train_steps[-1])
            ),

            "validation_steps": (
                float(validation_steps[0]),
                float(validation_steps[-1])
            ),

            "test_steps": (
                float(test_steps[0]),
                float(test_steps[-1])
            ),

            "best_iteration": int(
                pipeline.named_steps[
                    "classifier"
                ].best_iteration
            ),

            "xgb_parameters": XGB_PARAMS.copy(),

            "evaluation_metrics": EVALUATION_METRICS.copy(),

            **metrics
        }

        # Save pipeline and settings
        save_model(
            pipeline,
            settings
        )

        logger.info(
            "Training workflow completed successfully."
        )

    except Exception:

        logger.exception(
            "Training workflow failed."
        )

        raise


if __name__ == "__main__":
    main()
