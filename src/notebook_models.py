
"""Candidate training for the chronological notebook comparison."""

from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import RANDOM_STATE, XGB_PARAMS


def train_candidates(X_train, y_train, X_validation, y_validation):
    """Fit five candidates; use validation only for training and selection."""
    fraud_count = int(y_train.sum())
    if fraud_count == 0:
        raise ValueError("Training data contains no fraud cases.")

    scale_pos_weight = (len(y_train) - fraud_count) / fraud_count

    xgb_parameters = XGB_PARAMS.copy()
    xgb_parameters["scale_pos_weight"] = scale_pos_weight
    xgboost = XGBClassifier(**xgb_parameters)
    xgboost.fit(
        X_train,
        y_train,
        eval_set=[(X_validation, y_validation)],
        verbose=False,
    )

    catboost = CatBoostClassifier(
        iterations=300,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        boosting_type="Plain",
        random_seed=RANDOM_STATE,
        thread_count=-1,
        allow_writing_files=False,
        verbose=False,
    )
    catboost.fit(
        X_train,
        y_train,
        eval_set=(X_validation, y_validation),
        early_stopping_rounds=50,
        verbose=False,
    )

    lightgbm = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    lightgbm.fit(
        X_train,
        y_train,
        eval_X=X_validation,
        eval_y=y_validation,
        eval_metric="auc",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            solver="saga",
            max_iter=100,
            tol=0.001,
            random_state=RANDOM_STATE,
        ),
    )
    logistic.fit(X_train, y_train)

    forest = BalancedRandomForestClassifier(
        n_estimators=100,
        sampling_strategy="all",
        replacement=True,
        bootstrap=False,
        max_features="sqrt",
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    forest.fit(X_train, y_train)

    return {
        "XGBoost": xgboost,
        "CatBoost": catboost,
        "LightGBM": lightgbm,
        "Logistic Regression": logistic,
        "Balanced Random Forest": forest,
    }