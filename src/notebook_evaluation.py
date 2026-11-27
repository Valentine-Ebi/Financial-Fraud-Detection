"""Validation selection and final evaluation for the presentation notebook."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import MODEL_FEATURES


THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99, 0.995, 0.999)


def validation_table(models: dict, X_validation: pd.DataFrame, y_validation: pd.Series) -> pd.DataFrame:
    """Rank fitted candidates using validation F1 after threshold selection."""
    rows = []
    for name, model in models.items():
        scores = model.predict_proba(X_validation)[:, 1]
        if len(scores) != len(y_validation) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid validation scores from {name}.")
        candidates = []
        for threshold in THRESHOLDS:
            predictions = scores >= threshold
            candidates.append((f1_score(y_validation, predictions, zero_division=0), threshold))
        best_f1, threshold = max(candidates, key=lambda row: (row[0], -row[1]))
        predictions = scores >= threshold
        tn, fp, fn, tp = confusion_matrix(y_validation, predictions, labels=[0, 1]).ravel()
        rows.append({
            "Model": name,
            "Average precision": average_precision_score(y_validation, scores),
            "ROC AUC": roc_auc_score(y_validation, scores),
            "Threshold": threshold,
            "Precision": precision_score(y_validation, predictions, zero_division=0),
            "Recall": recall_score(y_validation, predictions, zero_division=0),
            "F1": best_f1,
            "Fraud detected": int(tp),
            "Fraud missed": int(fn),
            "False alarms": int(fp),
        })
    return pd.DataFrame(rows).sort_values(
        ["F1", "Average precision", "Model"], ascending=[False, False, True]
    ).reset_index(drop=True)


def selected_feature_importance(name: str, model) -> pd.DataFrame:
    """Report model-based importance without using held-out test data."""
    if name == "Logistic Regression":
        fitted = model.named_steps["logisticregression"]
        importance = np.abs(fitted.coef_[0])
    else:
        importance = model.feature_importances_
    return pd.DataFrame({"Feature": MODEL_FEATURES, "Importance": importance}).sort_values(
        "Importance", ascending=False
    ).reset_index(drop=True)


def evaluate_test(model, X_test: pd.DataFrame, y_test: pd.Series, threshold: float) -> dict:
    """Evaluate the validation-selected model once on the held-out period."""
    if y_test.nunique() != 2:
        raise ValueError("The test period must contain both classes.")
    scores = model.predict_proba(X_test)[:, 1]
    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    return {
        "Transactions": len(y_test),
        "Fraud cases": int(y_test.sum()),
        "Threshold": float(threshold),
        "Average precision": average_precision_score(y_test, scores),
        "ROC AUC": roc_auc_score(y_test, scores),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "True negatives": int(tn),
        "False alarms": int(fp),
        "Fraud missed": int(fn),
        "Fraud detected": int(tp),
    }
