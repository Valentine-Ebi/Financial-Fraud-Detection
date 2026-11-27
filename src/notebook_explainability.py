"""SHAP explanations for the validation-selected notebook model."""

import pandas as pd
import shap


def make_selected_explainer(model, background: pd.DataFrame):
    """Explain the selected model's fraud probability with a fixed background."""
    feature_names = background.columns.tolist()

    def fraud_probability(values):
        features = pd.DataFrame(values, columns=feature_names)
        return model.predict_proba(features)[:, 1]

    return shap.Explainer(
        fraud_probability,
        background,
        algorithm="permutation",
        feature_names=feature_names,
        seed=42,
    )
