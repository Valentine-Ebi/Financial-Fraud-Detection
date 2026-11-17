
from pathlib import Path

# =====================================================
# PROJECT DIRECTORIES
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "Data"
RAW_DATA_PATH = DATA_DIR / "Raw" / "Financial_Fraud_Detection.csv"
PROCESSED_DATA_DIR = DATA_DIR / "Processed"

MODEL_DIR = PROJECT_DIR / "Models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

LOG_DIR = PROJECT_DIR / "logs"

# =====================================================
# MODEL FILE PATHS
# =====================================================

PIPELINE_MODEL_PATH = (
    MODEL_DIR / "xgboost_chronological_pipeline.joblib"
)

PIPELINE_SETTINGS_PATH = (
    MODEL_DIR / "chronological_pipeline_settings.joblib"
)

# Existing model files: preserve them
MODEL_PATH = MODEL_DIR / "xgboost_chronological_model.joblib"
SETTINGS_PATH = MODEL_DIR / "chronological_model_settings.joblib"

# =====================================================
# FEATURE CONFIGURATION
# =====================================================

NUMERIC_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

TRANSACTION_TYPES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER"
]

MODEL_FEATURES = NUMERIC_FEATURES + [
    f"type_{transaction_type}"
    for transaction_type in TRANSACTION_TYPES
]

REQUIRED_COLUMNS = NUMERIC_FEATURES + [
    "type",
    "isFraud"
]

# =====================================================
# CHRONOLOGICAL DATA SPLIT
# =====================================================

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

# =====================================================
# MODEL CONFIGURATION
# =====================================================

DECISION_THRESHOLD = 0.99

RANDOM_STATE = 42

XGB_PARAMS = {
    "objective": "binary:logistic",
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 8,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "eval_metric": "aucpr",
    "early_stopping_rounds": 30,
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

# =====================================================
# EVALUATION CONFIGURATION
# =====================================================

EVALUATION_METRICS = [
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "f1"
]

CONFUSION_MATRIX_LABELS = [0, 1]
