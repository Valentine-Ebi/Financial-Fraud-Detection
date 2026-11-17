
import joblib
import numpy as np
import pandas as pd

from .config import (
    PIPELINE_MODEL_PATH,
    PIPELINE_SETTINGS_PATH
)

from .preprocessing import validate_transactions
from .utils import setup_logger


logger = setup_logger(__name__)


def load_model_bundle():
    """
    Load the trained fraud detection pipeline and its settings.
    """

    try:
        if not PIPELINE_MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Pipeline model not found: {PIPELINE_MODEL_PATH}"
            )

        if not PIPELINE_SETTINGS_PATH.is_file():
            raise FileNotFoundError(
                f"Pipeline settings not found: {PIPELINE_SETTINGS_PATH}"
            )

        pipeline = joblib.load(PIPELINE_MODEL_PATH)
        settings = joblib.load(PIPELINE_SETTINGS_PATH)

        # Validate the loaded pipeline
        if not hasattr(pipeline, "predict_proba"):
            raise TypeError(
                "Loaded model does not support probability prediction."
            )

        if not hasattr(pipeline, "named_steps"):
            raise TypeError(
                "Loaded model is not a Scikit-learn Pipeline."
            )

        if "preprocessor" not in pipeline.named_steps:
            raise ValueError(
                "Pipeline is missing its preprocessing step."
            )

        if "classifier" not in pipeline.named_steps:
            raise ValueError(
                "Pipeline is missing its classifier step."
            )

        # Validate model settings
        if not isinstance(settings, dict):
            raise TypeError(
                "Model settings must be stored as a dictionary."
            )

        required_settings = ["threshold", "features"]

        missing_settings = [
            key for key in required_settings
            if key not in settings
        ]

        if missing_settings:
            raise ValueError(
                f"Missing model settings: {missing_settings}"
            )

        threshold = float(settings["threshold"])

        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(
                "Model decision threshold must be between 0 and 1."
            )

        feature_names = settings["features"]

        if not isinstance(feature_names, list):
            raise TypeError(
                "Model feature names must be stored as a list."
            )

        # Confirm that settings match the fitted preprocessor
        actual_features = (
            pipeline.named_steps["preprocessor"]
            .get_feature_names_out()
            .tolist()
        )

        if feature_names != actual_features:
            raise ValueError(
                "Stored feature names do not match the fitted pipeline."
            )

        logger.info(
            "Fraud detection pipeline loaded and validated successfully."
        )

        return {
            "pipeline": pipeline,
            "threshold": threshold,
            "feature_names": feature_names
        }

    except Exception:
        logger.exception(
            "Failed to load or validate model pipeline."
        )
        raise


def predict_fraud(transactions, model_bundle):
    """
    Generate fraud probabilities and classifications
    for incoming transactions.
    """

    try:
        if not isinstance(model_bundle, dict):
            raise TypeError(
                "Model bundle must be a dictionary."
            )

        required_keys = [
            "pipeline",
            "threshold",
            "feature_names"
        ]

        if not all(key in model_bundle for key in required_keys):
            raise ValueError(
                "Model bundle is incomplete."
            )

        data = validate_transactions(transactions)

        pipeline = model_bundle["pipeline"]
        threshold = float(model_bundle["threshold"])

        if not hasattr(pipeline, "predict_proba"):
            raise TypeError(
                "Pipeline does not support probability prediction."
            )

        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(
                "Invalid decision threshold."
            )

        probabilities = pipeline.predict_proba(data)[:, 1]

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Model generated invalid prediction probabilities."
            )

        predictions = (
            probabilities >= threshold
        ).astype("uint8")

        results = transactions.copy()

        results["fraud_probability"] = probabilities
        results["predicted_fraud"] = predictions

        results["prediction"] = results["predicted_fraud"].map({
            0: "Legitimate",
            1: "Fraud"
        })

        logger.info(
            "Prediction completed successfully for %s transactions.",
            len(results)
        )

        return results

    except Exception:
        logger.exception(
            "Fraud prediction failed."
        )
        raise
