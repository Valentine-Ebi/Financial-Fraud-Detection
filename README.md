# Financial Fraud Detection System

## Project Overview

This project focuses on developing a machine learning-based financial fraud detection system using Python and XGBoost. The goal is to identify potentially fraudulent financial transactions, reduce unnecessary alerts, and build a reliable solution that can eventually be deployed.

The project is currently in the model development and evaluation stage. The final deployment approach has not yet been decided.

## Problem Statement

Fraudulent financial transactions can result in financial losses for individuals and financial institutions. Detecting suspicious transactions is challenging because fraudulent activities represent a small proportion of total transactions.

This project aims to develop a model that distinguishes potentially fraudulent transactions from legitimate ones while balancing fraud detection performance with false alarms.

## Dataset

The project uses a simulated financial transaction dataset containing transaction amounts, transaction types, account balances, and fraud labels.

- Total cleaned transactions: 4,963,726
- Legitimate transactions: 4,959,815
- Fraudulent transactions: 3,911
- Fraud prevalence: approximately 0.079%

The dataset is highly imbalanced. You can access the dataset using this link [https://www.kaggle.com/datasets/ealaxi/paysim1].

## Methodology

1. **Data cleaning:** Removed a record with a missing fraud label.
2. **Feature engineering:** Prepared transaction-related features for model training.
3. **Chronological data splitting:** Divided transactions into training, validation, and test sets based on transaction time to evaluate performance on later transactions.
4. **Model development:** Trained an XGBoost classifier to identify potentially fraudulent transactions.
5. **Threshold evaluation:** Compared decision thresholds using validation data to examine the trade-off between fraud detection and false alarms.
6. **Final evaluation:** Evaluated the selected model on a held-out chronological test set.

## Current Model Results

The current chronological XGBoost model was evaluated on the test set using a decision threshold of 0.990.

| Metric | Test Result |
|---|---:|
| Average Precision | 0.7412 |
| ROC-AUC | 0.9989 |
| Precision | 77.40% |
| Recall | 65.53% |
| F1-score | 0.7097 |

### Test Set Outcomes

- True positives: 346 fraudulent transactions correctly identified.
- False positives: 101 legitimate transactions incorrectly flagged.
- False negatives: 182 fraudulent transactions missed.
- True negatives: 952,563 legitimate transactions correctly classified.

At this threshold, the model flagged 447 transactions, of which 346 were fraudulent.

These results provide an initial evaluation of the model. Further work is required to improve reliability and determine how well it generalizes to real financial transactions.

## Tools and Technologies

- Python
- Google Colab
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Git and GitHub
- Visual Studio Code

## Current Limitations

- The dataset is simulated and may not fully represent real-world financial fraud.
- The model misses some fraudulent transactions.
- The decision threshold has not been validated against the actual costs of missed fraud and false alarms.
- Additional testing is needed to assess performance stability over time.
- The model has not yet been integrated into a deployed application or validated for production use.

## Next Steps

- Investigate false negatives and improve fraud detection.
- Validate feature availability and prevent data leakage.
- Evaluate performance across different time periods and transaction types.
- Select an operating threshold based on practical fraud detection requirements.
- Add automated tests, input validation, and model prediction checks.
- Assess deployment options after the model and project requirements are better established.
- Validate the solution on appropriate real-world data before operational use.

## Repository Contents

- `Financial Fraud_Detection.ipynb` — notebook containing the project analysis and model development.
- `.gitignore` — excludes datasets, saved model files, and temporary files from version control.
- `README.md` — project overview, methodology, current results, limitations, and next steps.

## Project Status

**In development — working toward a deployable fraud detection system.**

This project is currently intended for learning, experimentation, and mentorship. Production readiness will require further validation, testing, security controls, and operational monitoring.

