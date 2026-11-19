# AI-Powered Financial Fraud Detection and Monitoring System
## 1. Project Overview

Financial fraud is a significant challenge for financial institutions, particularly in digital payment systems where large volumes of transactions occur daily. Detecting potentially fraudulent transactions early is essential for reducing financial losses and protecting customers.

This project develops an **AI-powered financial fraud detection and monitoring system** using the XGBoost machine learning algorithm to identify potentially fraudulent financial transactions.

The system evaluates transaction characteristics, estimates the probability of fraud, and classifies transactions using a configurable decision threshold. Transactions identified as potentially fraudulent can be flagged for further investigation by fraud analysts or financial institutions.

The model is designed to support both batch transaction analysis and predictions on new transaction records through a reusable Scikit-learn Pipeline.

The project addresses the challenges of highly imbalanced financial transaction data through class imbalance handling, chronological data splitting, feature engineering and appropriate model evaluation techniques.

The final model achieved an Average Precision of **0.9668**, a ROC-AUC of **0.9995**, and an F1-score of **0.8835** on the chronological test dataset at a decision threshold of **0.99**.

By providing probability-based fraud assessment and transaction classification, the system establishes a foundation for integrating automated fraud alerts and transaction intervention mechanisms into financial transaction processing environments.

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
Dataset link: [PaySim Financial Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1)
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

The model uses five selected raw input columns:

- `step`
- `type`
- `amount`
- `oldbalanceOrg`
- `oldbalanceDest`

The customer identifier columns, post-transaction balance columns, `isFlaggedFraud`, and the target variable `isFraud` are excluded from the model inputs.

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

The training dataset is used to fit the model, while the validation dataset supports early stopping and model selection. The chronological test dataset is used for final performance evaluation.

**Test Evaluation Note:** The chronological test dataset was used for final performance evaluation. An earlier provisional evaluation was conducted at a different decision threshold; the final reported results use the threshold of **0.99**.

## 6. Model Development

### Algorithm: XGBoost Classifier

The project uses XGBoost, a gradient-boosting algorithm known for its effectiveness in structured and tabular datasets.

### Key Model Configuration

| Parameter | Value |
|---|---:|
| Objective | binary:logistic |
| Number of estimators | 500 |
| Learning rate | 0.05 |
| Maximum depth | 8 |
| Minimum child weight | 5 |
| Subsample | 0.8 |
| subsample ratio per tree (colsample_bytree) | 0.8 |
| Evaluation metric | AUC-PR |
| Early stopping rounds | 30 |
| Random state | 42 |
| Tree method	| hist |
| Number of jobs |	-1 |
| Scale positive weight | Calculated from training class distribution |

The model uses early stopping based on chronological validation data. Although the configured maximum number of estimators is 500, training may stop earlier when validation performance no longer improves. The selected best iteration is recorded in the saved model settings.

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
│   └── Processed/
│
├── Docs/
├── Models/
│   ├── xgboost_chronological_model.joblib
│   ├── chronological_model_settings.joblib
│   ├── xgboost_chronological_pipeline.joblib
│   └── chronological_pipeline_settings.joblib
│
├── Notebooks/
│   └── Financial_Fraud_Detection.ipynb
│
├── Reports/
├── logs/
│   └── fraud_detection.log
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
│
├── tests/
│   └── test_predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

### Module Responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Centralized paths, features, model parameters, thresholds and evaluation settings |
| `preprocessing.py` | Validates incoming transaction data before prediction |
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

- NumPy

- Pandas

- Scikit-learn

- XGBoost

- Joblib

- Pytest (for automated testing)

Install all dependencies from the project root directory:

    pip install -r requirements.txt

To run the automated tests:

    python -m pytest tests/test_predict.py -v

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

The trained model can be loaded independently of the training process using the saved model pipeline. The pipeline automatically applies the required preprocessing and generates predictions for new transactions.

**Example:**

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
| `fraud_probability` | Model-estimated probability that a transaction is fraudulent |
| `predicted_fraud` | Binary classification: 0 (Legitimate) or 1 (Fraud) |
| `prediction` | Human-readable classification: Legitimate or Fraud |

**Decision Threshold:** The model uses a decision threshold of 0.99, retrieved from the saved model settings. Transactions with a predicted fraud probability greater than or equal to this threshold are classified as fraudulent.

## 11. Logging and Error Handling

The project implements logging and exception handling to improve maintainability, monitoring, and troubleshooting.

### Logging

Logging captures important application events, including:

- Dataset loading.
- Model training and evaluation.
- Pipeline loading and validation.
- Prediction completion.
- Errors during data processing, training, or inference.

Log messages are written to the project log file and displayed in the terminal, making it easier to monitor execution and investigate errors.

### Input Validation and Error Handling

The project validates incoming transaction data before generating predictions. Validation checks include:

- Missing required columns.
- Missing values.
- Unsupported transaction types.
- Non-numeric or invalid numerical values.
- Infinite numerical values.
- Negative numerical values.

Exceptions are raised when invalid inputs or operational errors are encountered, preventing the application from silently processing invalid data.

### Automated Testing

The project includes automated tests to verify important prediction and validation behaviours.

Run the test suite from the project root directory using:

```bash
python -m pytest tests/test_predict.py -v
```

The test suite currently contains **20 tests**, all of which passed during the latest test run.

## 12. Technologies Used

| Technology | Application |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation, cleaning and analysis |
| NumPy | Numerical computation and array operations |
| Scikit-learn | Data preprocessing, pipeline construction and model evaluation |
| XGBoost | Gradient boosting-based fraud classification |
| Joblib | Model and configuration serialization |
| Pytest | Automated testing and validation |
| Jupyter Notebook | Exploratory data analysis and model experimentation |
| VS Code | Python development environment |
| Git and GitHub | Version control and project documentation |

## 13. Limitations and Future Improvements

Although the current model demonstrates strong fraud detection performance, several areas could be improved in future development:

- **Threshold Optimization:** Further optimize the decision threshold based on operational costs, including false positives, missed fraud cases and fraud investigation resources.
- **Model Explainability:** Integrate SHAP (SHapley Additive exPlanations) to improve model interpretability and explain individual fraud predictions.
- **Real-Time Transaction Scoring:** Extend the system to support real-time fraud risk assessment as transactions occur.
- **Model Monitoring and Drift Detection:** Implement continuous performance monitoring to identify changes in transaction patterns and model performance over time.
- **Automated Retraining and Model Versioning:** Establish workflows for periodic model retraining, performance comparison and model version management.
- **Database and API Integration:** Integrate the model with a database or financial transaction API to support automated data retrieval and prediction.
- **Deployment:** Develop a REST API or interactive dashboard to make the fraud detection system accessible to users.

**Deployment Consideration**

The current model is a research and development implementation. Despite its strong evaluation results, it requires further validation, monitoring, security assessment and operational testing before deployment in a live financial environment.

## 14. Conclusion

This project demonstrates the application of machine learning to financial fraud detection using a highly imbalanced financial transaction dataset.

By combining chronological data splitting, XGBoost classification, class imbalance handling, appropriate evaluation metrics and a reusable Scikit-learn Pipeline, the project establishes a structured approach to identifying potentially fraudulent financial transactions.

The final model achieved an Average Precision (AP) of **0.9668**, a ROC-AUC of **0.9995**, and an F1-score of **0.8835** on the chronological test dataset, using a decision threshold of **0.99**.

The project also demonstrates sound software engineering practices through the separation of training and inference, centralized configuration, input validation, logging, exception handling and automated testing.

Overall, the project demonstrates practical skills in data analysis, feature engineering, machine learning, model evaluation and Python software development, while providing a foundation for further development into a deployable fraud detection system.