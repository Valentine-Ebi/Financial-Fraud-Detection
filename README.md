# 🛡️ Fraud Intelligence
## AI-Powered Financial Fraud Detection & Monitoring System

**Machine Learning | Financial Fraud Detection | XGBoost | Streamlit | Supabase | Python**

Fraud Intelligence is an AI-powered financial fraud detection and monitoring application that uses machine learning to identify potentially fraudulent transactions, assess transaction risk, visualize suspicious activity, support investigations, and manage analysis reports.

The system combines a trained **XGBoost classification pipeline** with an interactive **Streamlit dashboard**, **Google authentication**, and **Supabase cloud report storage**.

**Live Application:** https://fraud-intelligence1.streamlit.app

**Dataset:** [PaySim Financial Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1)

> **Access Notice:** The live application uses Google authentication with an authorized-email allowlist. Dashboard access is restricted to approved Google accounts.

---

## 1. Project Overview

Financial fraud is a significant challenge for financial institutions, particularly in digital payment systems where large volumes of transactions occur daily. Detecting potentially fraudulent transactions early is essential for reducing financial losses and protecting customers.

Traditional rule-based fraud detection approaches can struggle to identify complex or evolving transaction patterns. Machine learning offers an additional approach to risk assessment by learning relationships between transaction characteristics and historical fraud labels.

Fraud Intelligence was developed to support financial fraud analysis through automated transaction classification, probability-based risk assessment, analytical dashboards, and investigative reporting.

The project addresses key challenges associated with highly imbalanced fraud data, including model selection, chronological evaluation, class imbalance handling, and the operational trade-off between false alerts and undetected fraud.

The final XGBoost model achieved the following results on its recorded chronological test dataset:

| Metric | Result |
|---|---:|
| Average Precision (PR-AUC) | 0.96684 |
| ROC-AUC | 0.99945 |
| Precision | 0.91817 |
| Recall | 0.85144 |
| F1-score | 0.88355 |
| Decision threshold | 0.99 |

These results describe evaluation on the PaySim dataset, not verified performance on real banking transactions.

## 2. Project Objectives

The project's objectives are to:


1. Explore and understand financial transaction data.
2. Identify patterns associated with fraudulent transactions.
3. Address severe class imbalance.
4. Develop an XGBoost classification model.
5. Apply chronological splitting to simulate real-world fraud detection.
6. Evaluate model performance using appropriate classification metrics.
7. Build a reusable Scikit-learn Pipeline.
8. Separate model training and inference logic.
9. Implement input validation, logging, and exception handling.
10. Deploy the trained model through an interactive web application.
11. Provide fraud analytics and transaction investigation capabilities.
12. Support cloud-based report management and authenticated user access.
13. Validate the application's functionality using automated tests and practical demonstrations.

## 3. Dataset Description

The project uses the **PaySim synthetic financial transaction dataset**, which simulates mobile-money transaction activity.

**Dataset dimensions:** 6,362,620 rows × 11 columns.

### Dataset columns

| Column | Description |
|---|---|
| `step` | Transaction time step |
| `type` | Transaction category |
| `amount` | Transaction amount |
| `nameOrig` | Originating customer identifier |
| `oldbalanceOrg` | Originating account balance before the transaction |
| `newbalanceOrig` | Originating account balance after the transaction |
| `nameDest` | Destination customer identifier |
| `oldbalanceDest` | Destination account balance before the transaction |
| `newbalanceDest` | Destination account balance after the transaction |
| `isFraud` | Fraud classification label |
| `isFlaggedFraud` | Flag assigned by the original simulation |

### Target variable

The classification target is `isFraud`:

- `0` — Legitimate transaction
- `1` — Fraudulent transaction

### Class distribution

| Class | Records | Percentage |
|---|---:|---:|
| Legitimate | 6,354,407 | 99.871% |
| Fraudulent | 8,213 | 0.129% |
| **Total** | **6,362,620** | **100%** |

Because fraudulent transactions represent only approximately **0.129%** of the dataset, accuracy alone would be misleading.

The project therefore emphasizes Average Precision, ROC-AUC, precision, recall, F1-score, and confusion matrix analysis.

## 4. Data Preparation and Feature Engineering

The machine learning pipeline uses five raw input columns:

- `step`
- `type`
- `amount`
- `oldbalanceOrg`
- `oldbalanceDest`

The customer identifiers, post-transaction balances, existing fraud flag and target label are excluded from inference inputs.

This design is intended to reduce leakage from information that may not be available before or during a transaction risk assessment.

### Feature encoding

Four numerical features are retained, while the categorical transaction type is converted into five indicator variables using one-hot encoding.

The resulting nine features are:

```text
step
amount
oldbalanceOrg
oldbalanceDest
type_CASH_IN
type_CASH_OUT
type_DEBIT
type_PAYMENT
type_TRANSFER
```

The model uses a fitted Scikit-learn preprocessing transformer combined with XGBoost in a reusable prediction pipeline.

### Input validation

Before prediction, the system validates incoming transaction records for problems including:

- Missing required columns
- Empty datasets
- Missing values
- Unsupported transaction types
- Invalid numeric values
- Infinite values
- Negative transaction amounts or account balances

Invalid input data is rejected rather than silently processed.

## 5. Chronological Data Splitting

The dataset was divided chronologically using the `step` variable to evaluate the model on transactions occurring later than the training data.

| Dataset | Transaction steps | Records |
|---|---|---:|
| Training | 1–520 | 6,082,007 |
| Validation | 521–631 | 191,147 |
| Testing | 632–743 | 89,466 |

The training set is used for model fitting, the validation set supports model selection and early stopping, and the test set provides a final held-out evaluation.

Chronological splitting provides a more realistic temporal evaluation than randomly mixing earlier and later transactions, although it does not fully replicate a live banking environment.

## 6. Model Development

### Selected algorithm: XGBoost

XGBoost is an ensemble machine learning algorithm based on gradient-boosted decision trees. It is particularly effective for many structured, tabular classification problems.

The project also documents experiments and comparisons involving other classification approaches, including Logistic Regression, Balanced Random Forest and CatBoost.

### XGBoost configuration

| Parameter | Value |
|---|---|
| Objective | `binary:logistic` |
| Maximum estimators | 500 |
| Learning rate | 0.05 |
| Maximum depth | 8 |
| Minimum child weight | 5 |
| Subsample | 0.8 |
| Column subsample | 0.8 |
| Tree method | `hist` |
| Evaluation metric | `aucpr` |
| Early stopping rounds | 30 |
| Random state | 42 |
| Best iteration | 497 |
| Positive class weight | 1051.0683 |

### Class imbalance handling

The model uses `scale_pos_weight` to increase the influence of the minority fraud class during training.

The weighting is calculated from the relative prevalence of legitimate and fraudulent transactions in the training set.

### Decision threshold

Fraud Intelligence applies a final decision threshold of **0.99**.

Transactions with estimated fraud probabilities greater than or equal to this threshold are classified as potentially fraudulent.

This high threshold prioritizes precision and reduces false alerts, but it also increases the possibility of missing fraudulent transactions.

The threshold should be reconsidered for different operational environments and investigation costs.

## 7. Model Evaluation

### Chronological holdout results

| Evaluation metric | Test result |
|---|---:|
| Average Precision | 0.96684 |
| ROC-AUC | 0.99945 |
| Precision | 91.82% |
| Recall | 85.14% |
| F1-score | 88.35% |

### Confusion matrix

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 88,119 | 95 |
| Fraud | 186 | 1,066 |

### Results interpretation

The model correctly detected **1,066 fraudulent transactions** and missed **186 fraudulent transactions** in the chronological test dataset.

It also incorrectly flagged **95 legitimate transactions**.

The test results demonstrate strong discrimination on the held-out PaySim data. However, the model should not be assumed to achieve equivalent performance on transactions from real financial institutions.

### Notebook workflow

The presentation notebooks are in `Notebooks/` and run in this order:

1. `01_Exploratory_Data_Analysis.ipynb` preserves the original full-dataset EDA charts and descriptive findings in a separate notebook.
2. `02_Model_Development.ipynb` trains XGBoost, CatBoost, logistic regression, and balanced random forest on the same chronological training period. It chooses a model and threshold from validation results, presents that model's feature importance, and evaluates only that model on the held-out test period. SHAP then shows how individual features contribute to the selected model's fraud probabilities across a validation sample and two example test transactions.

Install notebook dependencies with `pip install -r requirements-notebooks.txt` from the project root, then open the notebooks in VS Code. The raw PaySim CSV is expected at `Data/Raw/Financial_Fraud_Detection.csv`.

SHAP is included in `requirements-notebooks.txt`. Its explanations describe model behavior; they do not alter model selection or test performance.

The saved modelling notebook reports the same rounded chronological XGBoost test results shown above and includes global and individual SHAP plots. Feature importance and SHAP describe model behavior; they do not establish causation.

## 8. Fraud Intelligence Application

The trained model is deployed as an interactive Streamlit web application.

The application provides five main functional sections.

### 8.1 Home — Model Overview

The Home page introduces Fraud Intelligence and displays model information, including:

1. Detection algorithm
2. Decision threshold
3. Number of input features
4. Latest analysis snapshot
5. Summary of analyzed and flagged transactions

### 8.2 Detect — Fraud Detection

The Fraud Detection page allows users to upload compatible CSV files and generate batch predictions.

The prediction workflow:

1. Accepts uploaded transaction data.
2. Validates the required fields.
3. Applies the saved preprocessing pipeline.
4. Generates fraud probabilities.
5. Classifies transactions using the configured threshold.
6. Displays prediction results and summary statistics.
7. Supports saving prediction reports for subsequent review.

### 8.3 Charts — Fraud Analytics

The Fraud Analytics page helps users examine transaction patterns and prediction outcomes through interactive visualizations.

It supports analysis of fraud-related metrics, transaction distributions, risk patterns, and flagged transaction values.

### 8.4 Review — Transaction Investigation

The Transaction Investigation section supports closer examination of suspicious transactions.

Users can filter and review transaction records using available investigation criteria, including transaction type, amount, and fraud probability.

The purpose is to help analysts prioritize records requiring further assessment.

### 8.5 Reports — Report Management

The Report Management page allows authenticated users to work with previously generated analysis reports.

Supported workflows include:

1. Listing saved reports
2. Loading eligible prediction reports
3. Downloading saved reports
4. Deleting reports with confirmation
5. Protecting an active report from accidental deletion

Report management integrates with Supabase cloud storage.

## 9. Application Architecture

Fraud Intelligence separates machine learning development, prediction logic, dashboard functionality, authentication, and report storage.

### Processing architecture

```text
              FINANCIAL TRANSACTION DATA
                         |
                         v
                  CSV File Upload
                         |
                         v
                 Input Validation
                         |
                         v
             Saved Scikit-learn Pipeline
                         |
                 +-------+-------+
                 |               |
                 v               v
           Preprocessing      XGBoost Model
                 |               ^
                 +---------------+
                         |
                         v
                Fraud Probabilities
                         |
                         v
               Decision Threshold
                       0.99
                         |
                         v
                Prediction Results
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
          Analytics   Investigation  Reports
                                     |
                                     v
                               Supabase Storage
```

Authentication is managed through Google's sign-in flow and an application-level approved-email allowlist.

Cloud report access is scoped to the authenticated user's account identifier.



## Application Screenshots

### Model Overview

The Fraud Intelligence dashboard displays the XGBoost model,
decision threshold, input features and analysis summary.

![Fraud Intelligence Model Overview](image.png)

### Supabase Cloud Report Management

Fraud Intelligence supports account-specific report storage,
retrieval and management using Supabase.

![Supabase Cloud Reports](image-1.png)


### Project structure

```text
Fraud_Detection_Project/
|
|-- app.py
|-- README.md
|-- requirements.txt
|-- requirements-notebooks.txt
|-- .gitignore
|
|-- .streamlit/
|-- Models/
|   |-- xgboost_chronological_pipeline.joblib
|   |-- chronological_pipeline_settings.joblib
|   |-- xgboost_chronological_model.joblib
|   |-- chronological_model_settings.joblib
|
|-- Notebooks/
|   |-- 01_Exploratory_Data_Analysis.ipynb
|   |-- 02_Model_Development.ipynb
|
|-- src/
|   |-- config.py
|   |-- preprocessing.py
|   |-- train.py
|   |-- notebook_data.py
|   |-- notebook_evaluation.py
|   |-- notebook_explainability.py
|   |-- notebook_models.py
|   |-- predict.py
|   |-- batch_predict.py
|   |-- utils.py
|
|-- tests/
|   |-- test_predict.py
|   |-- test_dashboard_modules.py
|
|-- Data/
|-- Reports/
|-- Docs/
```

The structure above summarizes the principal development components. Local datasets, generated reports, secrets, and archived files may not be included in the public repository.

### Core modules

| Module | Responsibility |
|---|---|
| `app.py` | Streamlit user interface and application workflow |
| `src/config.py` | Central configuration and model paths |
| `src/preprocessing.py` | Transaction data preprocessing and validation |
| `src/train.py` | Model training, chronological splitting and evaluation |
| `src/notebook_data.py` | Notebook data loading, chronological splitting, and feature preparation |
| `src/notebook_evaluation.py` | Validation comparison, selected-model feature importance, and final test evaluation |
| `src/notebook_explainability.py` | SHAP explanations for the selected model |
| `src/notebook_models.py` | Candidate model training for validation comparison |
| `src/predict.py` | Model loading and prediction |
| `src/batch_predict.py` | Batch prediction processing |
| `src/utils.py` | Supporting utilities and logging |

## 10. Authentication and Cloud Storage

### Google authentication

Fraud Intelligence uses Streamlit's Google authentication integration.

Only Google accounts included in the application's authorized-email configuration can access the dashboard for now.

Authentication is required before accessing the application's protected functionality.

### Supabase integration

Supabase is used for private cloud-based report storage.

The application supports:

- Saving generated reports
- Retrieving saved reports
- Downloading reports
- Confirmed report deletion
- Account-specific report separation

The cloud reporting workflow applies a **20 MB CSV upload limit**.

## 11. Technologies Used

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
| CatBoost and imbalanced-learn | Additional validation-only model candidates |
| SHAP | Global and individual explanations of the selected model |
| Streamlit | Interactive web application |
| Google OAuth | Account authentication |
| Supabase | Cloud report storage |
| Streamlit Community Cloud | Web application deployment |

## 12. Live Demonstration

**Application URL:** https://fraud-intelligence1.streamlit.app

### Demonstration workflow

1. Sign in using an authorized Google account.
2. Open the Fraud Detection section.
3. Upload a compatible CSV containing the required transaction fields.
4. Run the fraud detection process.
5. Review the generated risk scores and classifications.
6. Explore the Fraud Analytics dashboard.
7. Investigate flagged transactions.
8. View or download a generated report in Report Management.

The demonstration should use synthetic or appropriately authorized transaction data.

Streamlit Community Cloud may suspend the application after a period of inactivity, requiring the application to be reactivated before a demonstration.

## 13. Limitations

### Synthetic dataset

The model was developed using PaySim synthetic financial transaction data. Performance on real banking or financial institution data has not been independently established.

### Batch processing

The current application primarily supports CSV-based transaction analysis rather than direct real-time transaction interception.

## 14. Future Improvements

Potential future development includes:

- Real-time transaction scoring through secure APIs
- Automated transaction monitoring and alerting
- Role-based access controls for investigation teams
- Model monitoring and data drift detection
- Formal model versioning and retraining workflows
- Operational cost-based threshold optimization
- Enhanced audit trails and case management
- Integration with authorized financial transaction systems
- Production hosting with improved availability guarantees

These are proposed enhancements, not capabilities claimed to be present in the current release.

## 15. Conclusion

Fraud Intelligence demonstrates the end-to-end development of an AI-powered financial fraud detection system, from dataset exploration and machine learning model training to interactive deployment and cloud-based reporting.

The project combines chronological model evaluation, class imbalance handling, feature engineering, XGBoost classification, automated testing and a modular Python architecture.

On the recorded chronological test set, the final model achieved:

- **Average Precision:** 0.96684
- **ROC-AUC:** 0.99945
- **Precision:** 91.82%
- **Recall:** 85.14%
- **F1-score:** 88.35%

The Streamlit implementation extends the model into a practical demonstration application with fraud analytics, investigation tools, authenticated access and cloud report management.

Overall, the project demonstrates applied skills in **data analysis, machine learning, model deployment, software testing and cloud integration**, while providing a foundation for future research and operational development.
