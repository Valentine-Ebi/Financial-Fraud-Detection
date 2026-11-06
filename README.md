# AI-Powered Financial Transaction Monitoring and Fraud Detection System

## 1. Project Overview

This project focuses on developing a machine learning-based financial transaction monitoring system capable of identifying potentially fraudulent transactions before they are approved.

Using historical financial transaction data, the project applies data analysis, feature engineering and machine learning techniques to distinguish legitimate transactions from potentially fraudulent ones.

The final model uses an XGBoost Classifier to estimate the probability of fraud and applies a selected decision threshold to classify transactions for further investigation.

## 2. Problem Statement

Financial fraud presents significant risks to financial institutions and their customers. Detecting fraudulent transactions is particularly challenging because fraudulent activities represent only a small proportion of total transactions.

Traditional monitoring approaches may struggle to identify complex fraud patterns while minimising false alarms.

This project addresses this challenge by developing a machine learning model capable of identifying fraudulent transactions while maintaining a high fraud detection rate.

## 3. Project Objectives

- Analyse historical financial transaction data to identify patterns associated with fraudulent activities.
- Perform data cleaning and exploratory data analysis.
- Engineer relevant features for fraud detection.
- Train and evaluate machine learning models.
- Address the significant class imbalance between fraudulent and legitimate transactions.
- Develop a prediction pipeline for evaluating new transactions.
- Identify potentially fraudulent transactions using a selected classification threshold.

## 4. Dataset Description

The project uses a financial transaction dataset containing **6,362,620 transactions and 11 original columns**.

The dataset includes transaction details, customer identifiers, account balances before and after transactions, and fraud indicators.

### Original Dataset Columns

| No. | Column | Description |
|---:|---|---|
| 1 | `step` | Transaction time step |
| 2 | `type` | Type of transaction |
| 3 | `amount` | Transaction amount |
| 4 | `nameOrig` | Customer initiating the transaction |
| 5 | `oldbalanceOrg` | Originator's balance before transaction |
| 6 | `newbalanceOrig` | Originator's balance after transaction |
| 7 | `nameDest` | Transaction recipient |
| 8 | `oldbalanceDest` | Recipient's balance before transaction |
| 9 | `newbalanceDest` | Recipient's balance after transaction |
| 10 | `isFraud` | Indicates whether the transaction is fraudulent |
| 11 | `isFlaggedFraud` | Indicates whether the transaction was flagged by the original system |

The `type` column contains five transaction categories:

- CASH_IN
- CASH_OUT
- DEBIT
- PAYMENT
- TRANSFER

The transactions cover 743 time steps.

### Dataset Distribution

| Category | Number of Transactions |
|---|---:|
| Legitimate transactions | 6,354,407 |
| Fraudulent transactions | 8,213 |
| **Total** | **6,362,620** |

Fraudulent transactions represent approximately **0.1291%** of the dataset, demonstrating a significant class imbalance.

### Dataset Development Note

The initial exploratory experiments were conducted using smaller portions of the original dataset because only part of the file had been uploaded at that stage. And subsequently, the complete dataset used for the final modelling workflow.

The source dataset remained the same throughout the project. The difference was the amount of data available during the respective development stages.

The final model results presented in this README are based on the complete dataset.

## 5. Methodology

The project followed these major stages:

1. **Data Understanding:** Examined the dataset structure, variables, transaction types and fraud distribution.
2. **Data Preparation:** Prepared the transaction data for analysis and modelling.
3. **Exploratory Data Analysis:** Investigated transaction patterns and characteristics associated with fraudulent activities.
4. **Feature Engineering:** Selected and prepared nine model input features using information available before transaction approval.
5. **Class Imbalance Handling:** Applied class weighting to address the low proportion of fraudulent transactions.
6. **Model Development:** Explored machine learning algorithms and developed the final XGBoost model.
7. **Model Evaluation:** Evaluated performance using precision, recall, F1-score, ROC-AUC and Area Under the Precision-Recall Curve (AUPRC).
8. **Threshold Selection:** Selected a decision threshold using validation data, targeting fraud recall of at least 98%.
9. **Prediction Pipeline:** Developed a Python module to load the saved model, process new transactions and generate predictions.

## 6. Final Model Development

The final model was developed using the complete dataset and a chronological data-splitting strategy.

This approach preserves the temporal order of transactions and provides a more realistic assessment of how the model may perform on future transactions.

### Data Splitting

| Dataset | Transaction Steps | Transactions | Fraud Cases |
|---|---|---:|---:|
| Training | 1–520 | 6,082,007 | 5,781 |
| Validation | 521–631 | 191,147 | 1,180 |
| Testing | 632–743 | 89,466 | 1,252 |
| **Total** | **1–743** | **6,362,620** | **8,213** |

The test dataset was kept separate from model training, early stopping and decision threshold selection.

### Selected Algorithm

**XGBoost Classifier (XGBClassifier)**

The final model uses nine input features derived from the original dataset.

**Numerical features**
- `step`
- `amount`
- `oldbalanceOrg`
- `oldbalanceDest`

**Encoded categorical features**
- `type_CASH_IN`
- `type_CASH_OUT`
- `type_DEBIT`
- `type_PAYMENT`
- `type_TRANSFER`

The model uses transaction information available before approval. Post-transaction balance information, customer identifiers and the existing fraud flag are excluded from the prediction inputs.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | XGBoost Classifier |
| Best iteration | 633 |
| Class weighting (`scale_pos_weight`) | 1051.07 |
| Selected decision threshold | 0.965864 |
| Validation AUPRC | 0.94822 |

## 7. Final Model Performance

The final model was evaluated on the independent test dataset.

| Evaluation Metric | Test Result |
|---|---:|
| AUPRC | 96.89% |
| ROC-AUC | 99.952% |
| Precision | 76.99% |
| Recall | 98.08% |
| F1-Score | 86.27% |

### Confusion Matrix

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 87,847 | 367 |
| Fraud | 24 | 1,228 |

### Performance Interpretation

- The model correctly identified 1,228 fraudulent transactions.
- It missed 24 actual fraudulent transactions.
- It incorrectly flagged 367 legitimate transactions.
- It detected approximately 98.08% of fraudulent transactions in the test dataset.

These results demonstrate strong fraud detection performance, particularly in identifying fraudulent transactions while limiting false negatives.

## 8. Prediction Pipeline

A Python prediction module is included in the project under:

`src/predict.py`

The module provides functionality to:

- Load the saved XGBoost model and preprocessing components.
- Validate incoming transaction records.
- Encode transaction types using the saved encoder.
- Arrange input features in the required model order.
- Generate fraud probabilities.
- Classify transactions using the selected decision threshold.
- Return prediction results alongside the original transaction records.

The prediction output includes:

- `fraud_probability`
- `predicted_fraud`
- `prediction`

The classification labels are:

- Likely Legitimate
- Potential Fraud

## 9. Technologies and Tools

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Jupyter Notebook
- Visual Studio Code
- Git and GitHub

## 10. Project Structure

```text
Fraud_Detection_Project/
│
├── Data/
│   ├── Raw/
│   │   └── Financial_Fraud_Detection.csv
│   └── Processed/
│
├── Models/
│   └── pre_transaction_xgboost_model.joblib
│
├── Notebooks/
│   └── Financial Fraud_Detection.ipynb
│
├── src/
│   └── predict.py
│
├── Docs/
├── Reports/
│
├── README.md
└── .gitignore
```

**Note:** The raw dataset and saved model are excluded from GitHub through `.gitignore` because of their file sizes. They are maintained locally. But you can download the Raw Data on Kaggle via [https://www.kaggle.com/datasets/ealaxi/paysim1]

## 11. Limitations and Future Improvements

Although the final model demonstrates strong performance, further work could improve its practical application.

Potential improvements include:

- Evaluating model performance on newer, independently collected transaction data.
- Monitoring model performance for changes in fraud patterns (concept drift).
- Optimising the decision threshold based on investigation capacity and the cost of false positives and false negatives.
- Exploring model interpretability techniques to explain individual fraud predictions.
- Developing a production-ready deployment and monitoring workflow.

## 12. Project Status

**Status: Model Development and Evaluation Completed; Deployment and Monitoring Work Pending.**

This project demonstrates the application of machine learning techniques to financial fraud detection, from data exploration and preparation through model development, evaluation and prediction.

The final XGBoost model provides a foundation for an intelligent financial transaction monitoring system.