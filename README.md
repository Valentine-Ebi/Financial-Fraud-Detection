# AI-Powered Financial Fraud Detection and Monitoring System
## 1. Project Overview

Financial fraud is a significant challenge for financial institutions, particularly in digital payment systems where millions of transactions occur daily.

This project develops a machine learning-based fraud detection system using the XGBoost classification algorithm to identify potentially fraudulent financial transactions.

The project focuses on handling highly imbalanced transaction data, applying chronological data splitting to prevent temporal data leakage, evaluating model performance, and integrating preprocessing and classification into a reusable Scikit-learn Pipeline.

The final system supports both model training and prediction on new transaction records.

## 2. Project Objectives

The objectives of this project are to:

- Explore and understand financial transaction data.
- Identify patterns associated with fraudulent transactions.
- Address severe class imbalance.
- Develop an XGBoost classification model.
- Apply chronological splitting to simulate real-world fraud detection.
- Evaluate model performance using appropriate classification metrics.
- Build a reusable Scikit-learn Pipeline.
- Separate model training and inference logic.
- Implement input validation, logging, and exception handling.

## 3. Dataset Description

The project uses a financial transaction dataset containing approximately 6.36 million transaction records.

**Dataset dimensions:** 6,362,620 rows × 11 columns.

The original dataset contains the following columns:

| Column | Description |
|---|---|
| `step` | Time unit of the transaction |
| `type` | Transaction category |
| `amount` | Transaction amount |
| `nameOrig` | Originating customer identifier |
| `oldbalanceOrg` | Originating account balance before transaction |
| `newbalanceOrig` | Originating account balance after transaction |
| `nameDest` | Destination customer identifier |
| `oldbalanceDest` | Destination account balance before transaction |
| `newbalanceDest` | Destination account balance after transaction |
| `isFraud` | Indicates whether the transaction is fraudulent |
| `isFlaggedFraud` | Indicates whether the transaction was flagged by the original system |

### Target Variable

The target variable is `isFraud`:

- `0` – Legitimate transaction
- `1` – Fraudulent transaction

### Class Distribution

| Transaction class | Records |
|---|---:|
| Legitimate | 6,354,407 |
| Fraudulent | 8,213 |
| Total | 6,362,620 |

The dataset is highly imbalanced, with fraudulent transactions representing approximately 0.129% of all records.

This imbalance makes accuracy alone unsuitable as the primary evaluation metric.

## 4. Data Preparation and Feature Engineering

The model uses six selected raw input columns:

- `step`
- `type`
- `amount`
- `oldbalanceOrg`
- `oldbalanceDest`
- `isFraud`

The customer identifier columns and post-transaction balance columns are excluded from the selected model inputs.

### Feature Engineering

Four numerical features are retained:

1. `step`
2. `amount`
3. `oldbalanceOrg`
4. `oldbalanceDest`

The categorical `type` feature is transformed using One-Hot Encoding.

The resulting model contains nine features:

- `step`
- `amount`
- `oldbalanceOrg`
- `oldbalanceDest`
- `type_CASH_IN`
- `type_CASH_OUT`
- `type_DEBIT`
- `type_PAYMENT`
- `type_TRANSFER`

The preprocessing transformation is implemented using Scikit-learn's `ColumnTransformer` and `OneHotEncoder`.

## 5. Chronological Data Splitting

To simulate real-world financial fraud detection, the dataset is divided chronologically using the transaction `step` variable.

This approach ensures that future transactions are not used to train a model that is evaluated on earlier transactions.

| Dataset | Transaction steps | Records |
|---|---|---:|
| Training | 1–520 | 6,082,007 |
| Validation | 521–631 | 191,147 |
| Testing | 632–743 | 89,466 |

The training dataset is used to fit the model, the validation dataset supports early stopping, and the test dataset is reserved for final evaluation.

## 6. Model Development

### Algorithm: XGBoost Classifier

The project uses XGBoost, a gradient-boosting algorithm known for its effectiveness in structured and tabular datasets.

### Key Model Configuration

| Parameter | Value |
|---|---:|
| Objective | Binary Logistic |
| Number of estimators | 500 |
| Learning rate | 0.05 |
| Maximum depth | 8 |
| Minimum child weight | 5 |
| Subsample | 0.8 |
| Column sample by tree | 0.8 |
| Evaluation metric | AUC-PR |
| Early stopping rounds | 30 |
| Random state | 42 |

### Handling Class Imbalance

The model uses `scale_pos_weight` to account for the significant difference between legitimate and fraudulent transactions.

The weight is calculated using:

`scale_pos_weight = legitimate_transactions / fraudulent_transactions`

This gives greater importance to the minority fraud class during model training.

## 7. Model Evaluation

The final model is evaluated using the following metrics:

- Average Precision (AP)
- ROC-AUC
- Precision
- Recall
- F1-score
- Confusion Matrix

### Final Test Results

The selected decision threshold is **0.99**.

| Evaluation metric | Test result |
|---|---:|
| Average Precision | 0.96684 |
| ROC-AUC | 0.99945 |
| Precision | 0.9182 |
| Recall | 0.8514 |
| F1-score | 0.8835 |

### Confusion Matrix

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 88,119 | 95 |
| Fraud | 186 | 1,066 |

### Interpretation

The model correctly identified 1,066 fraudulent transactions while missing 186 fraudulent transactions.

It also generated 95 false alarms among legitimate transactions.

The results demonstrate strong discrimination between legitimate and fraudulent transactions on the chronological test dataset.

The decision threshold reflects a deliberate classification trade-off. A threshold of 0.99 prioritizes high-confidence fraud alerts, although it also means some transactions with elevated fraud probabilities will not be classified as fraud.

## 8. Model Pipeline and Project Architecture

The project was refactored into reusable Python modules.

A Scikit-learn Pipeline combines the fitted preprocessing transformer and XGBoost classifier, ensuring that incoming transaction records undergo the same feature transformation used during model development.

### Project Structure

```text
Financial-Fraud-Detection/
│
├── Data/
│   ├── Raw/
│   │   └── Financial_Fraud_Detection.csv
│   │
│   └── Processed/
│
├── Models/
│   ├── xgboost_chronological_model.joblib
│   ├── chronological_model_settings.joblib
│   ├── xgboost_chronological_pipeline.joblib
│   └── chronological_pipeline_settings.joblib
│
├── Notebooks/
│   └── Financial_Fraud_Detection.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
│
├── logs/
│   └── fraud_detection.log
│
├── README.md
└── .gitignore
```

### Module Responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Centralized paths, features, model parameters, thresholds and evaluation settings |
| `preprocessing.py` | Validates incoming transaction records |
| `train.py` | Loads data, performs chronological splitting, trains and evaluates the model, and saves artifacts |
| `predict.py` | Loads the saved Pipeline and generates fraud predictions |
| `utils.py` | Configures application logging |
| `__init__.py` | Initializes the `src` Python package |

### Separation of Training and Inference

The project separates model development from prediction.

**Training:** `train.py` handles data loading, validation, chronological splitting, preprocessing, model fitting, evaluation and artifact saving.

**Inference:** `predict.py` loads the saved Pipeline, validates new transaction records, generates fraud probabilities and applies the configured decision threshold.

The fitted preprocessing transformer and classifier are assembled into the Pipeline after their training steps. This approach accommodates XGBoost's validation-based early-stopping workflow.

## 9. Installation and Setup

### Requirements

- Python 3.10 or later
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib

Install the dependencies:

```bash
pip install pandas numpy scikit-learn xgboost joblib
```

### Dataset Setup

Place the original dataset in:

```text
Data/Raw/Financial_Fraud_Detection.csv
```

Run the following commands from the project root directory.

### Train the Model

```bash
python -m src.train
```

This executes the training workflow and saves the trained Pipeline and its settings in the `Models/` directory.

**Note:** Training is computationally intensive because of the dataset size and the XGBoost model configuration.

## 10. Making Predictions

The trained model can be loaded independently of the training process.

Example:

```python
import pandas as pd

from src.predict import (
    load_model_bundle,
    predict_fraud
)

# Load the saved model
model_bundle = load_model_bundle()

# Create sample transactions
transactions = pd.DataFrame({
    "step": [650, 700, 720],
    "type": ["PAYMENT", "TRANSFER", "CASH_OUT"],
    "amount": [1500.0, 500000.0, 250000.0],
    "oldbalanceOrg": [5000.0, 500000.0, 300000.0],
    "oldbalanceDest": [10000.0, 0.0, 50000.0]
})

# Generate predictions
results = predict_fraud(
    transactions,
    model_bundle
)

print(results)
```

### Prediction Output

The prediction function returns the original transaction records with three additional columns:

| Column | Description |
|---|---|
| `fraud_probability` | Estimated probability that a transaction is fraudulent |
| `predicted_fraud` | Binary classification: 0 or 1 |
| `prediction` | Human-readable classification: Legitimate or Fraud |

## 11. Logging and Error Handling

The refactored project includes logging and exception handling to improve maintainability and troubleshooting.

Logging captures important events, including:

- Dataset loading.
- Model training.
- Pipeline loading.
- Prediction completion.
- Errors during training or inference.

Log messages are written to the project log file and displayed in the terminal.

Input validation also checks for missing columns, missing values, unsupported transaction types, invalid numerical values, infinite values and negative numerical values.

## 12. Technologies Used

| Technology | Application |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Preprocessing, Pipeline and evaluation |
| XGBoost | Fraud classification |
| Joblib | Model serialization |
| Jupyter Notebook | Exploratory analysis and model development |
| VS Code | Python development environment |
| Git and GitHub | Version control and project documentation |

## 13. Limitations and Future Improvements

Potential areas for further development include:

- Threshold optimization based on operational fraud investigation costs.
- Model explainability using SHAP.
- Real-time transaction scoring.
- Fraud detection monitoring and model drift analysis.
- Automated retraining and model versioning.
- Integration with a database or financial transaction API.
- Deployment through a REST API or interactive dashboard.

The current model is a research and development implementation and should undergo additional validation, monitoring and operational testing before deployment in a live financial environment.

## 14. Conclusion

This project demonstrates the application of machine learning to financial fraud detection using a highly imbalanced transaction dataset.

By combining chronological data splitting, XGBoost classification, class imbalance handling, appropriate evaluation metrics and a reusable Scikit-learn Pipeline, the project establishes a structured approach to identifying potentially fraudulent financial transactions.

The refactoring also improves the project's software architecture by separating training and inference, centralizing configuration, implementing input validation, and introducing logging and exception handling.

The project demonstrates practical skills in data analysis, feature engineering, machine learning, model evaluation and Python software development.