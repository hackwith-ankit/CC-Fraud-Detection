# Software Requirements Specification (SRS)
## Credit Card Fraud Detection System

| Field | Detail |
|---|---|
| **Document Version** | 1.0 |
| **Date** | May 2026 |
| **Status** | Final |

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Overall Description](#2-overall-description)
3. [Functional Requirements](#3-functional-requirements)
4. [Non-Functional Requirements](#4-non-functional-requirements)
5. [System Architecture](#5-system-architecture)
6. [Data Requirements](#6-data-requirements)
7. [External Interface Requirements](#7-external-interface-requirements)
8. [Constraints & Assumptions](#8-constraints--assumptions)
9. [Appendix](#9-appendix)

---

## 1. Introduction

### 1.1 Purpose
This document specifies the software requirements for the **Credit Card Fraud Detection System** — an interactive machine learning web application designed to classify credit card transactions as fraudulent or legitimate.

### 1.2 Scope
The system ingests a historical transaction dataset, applies a preprocessing and machine learning pipeline, evaluates model performance through rich visualizations, and provides a real-time prediction interface. It is delivered as a single-page **Streamlit** web application.

### 1.3 Definitions & Acronyms

| Term | Meaning |
|---|---|
| **EDA** | Exploratory Data Analysis |
| **PCA** | Principal Component Analysis |
| **ML** | Machine Learning |
| **ROC-AUC** | Receiver Operating Characteristic – Area Under Curve |
| **SRS** | Software Requirements Specification |
| **LR** | Logistic Regression |
| **RF** | Random Forest Classifier |

### 1.4 References
- Kaggle Dataset: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Scikit-Learn Documentation: https://scikit-learn.org
- Streamlit Documentation: https://docs.streamlit.io

---

## 2. Overall Description

### 2.1 Product Perspective
A standalone desktop-accessible web application. No external APIs or databases are required. All processing is performed locally in-memory using the CSV dataset.

### 2.2 Product Functions (Summary)
- Load and cache a 284,807-row transaction dataset
- Perform feature scaling and class balancing
- Train two ML classifiers (Logistic Regression, Random Forest)
- Display evaluation metrics and visualizations
- Accept real-time transaction input and return a fraud/valid prediction

### 2.3 User Classes

| User | Description |
|---|---|
| **Student / Researcher** | Primary user. Explores the dashboard, reviews model metrics, and tests predictions |
| **Evaluator / Instructor** | Reviews the system to assess academic deliverables |

### 2.4 Operating Environment
- **OS:** Windows 10/11, macOS 12+, Ubuntu 20.04+
- **Python:** 3.9 or higher
- **Browser:** Any modern browser (Chrome, Firefox, Edge)
- **RAM:** Minimum 4 GB (8 GB recommended for the 150 MB dataset)

---

## 3. Functional Requirements

### FR-01 — Data Loading
- **ID:** FR-01
- **Description:** The system shall load `creditcard.csv` from the project root directory on startup.
- **Priority:** Critical
- **Detail:** If the file is not found, the system shall display a clear error message with a download link and halt further execution.

### FR-02 — Data Caching
- **ID:** FR-02
- **Description:** The system shall cache loaded data and trained models in memory using `@st.cache_data` and `@st.cache_resource` decorators to avoid redundant computation on user interaction.
- **Priority:** High

### FR-03 — Feature Scaling
- **ID:** FR-03
- **Description:** The system shall apply `StandardScaler` to the `Time` and `Amount` columns, normalizing them to zero mean and unit variance before model training.
- **Priority:** Critical

### FR-04 — Class Balancing via Random Undersampling
- **ID:** FR-04
- **Description:** The system shall balance the training dataset by randomly sampling valid transactions to match the count of fraudulent transactions, producing a 50/50 class split.
- **Priority:** Critical

### FR-05 — Train/Test Split
- **ID:** FR-05
- **Description:** The balanced dataset shall be split into 80% training and 20% test sets using stratified sampling (`stratify=y`, `random_state=42`).
- **Priority:** Critical

### FR-06 — Logistic Regression Model
- **ID:** FR-06
- **Description:** The system shall train a Logistic Regression classifier with `max_iter=1000` and `random_state=42`.
- **Priority:** Critical

### FR-07 — Random Forest Model
- **ID:** FR-07
- **Description:** The system shall train a Random Forest Classifier with `n_estimators=100` and `random_state=42`.
- **Priority:** Critical

### FR-08 — Overview Page
- **ID:** FR-08
- **Description:** The system shall display:
  - Four metric cards (Total Transactions, Valid, Fraud, Fraud Rate %)
  - A class distribution bar chart
  - A transaction amount histogram (filtered to < $500)
  - A horizontal bar chart of feature correlations with the target class
- **Priority:** High

### FR-09 — Preprocessing Page
- **ID:** FR-09
- **Description:** The system shall display a textual explanation of the preprocessing pipeline alongside side-by-side bar charts comparing class distribution before and after undersampling, plus a preview of the balanced dataset.
- **Priority:** Medium

### FR-10 — Model Evaluation Page
- **ID:** FR-10
- **Description:** The system shall allow the user to select a model and display:
  - Accuracy, Fraud Precision, Fraud Recall, and ROC-AUC as metric cards
  - A Confusion Matrix heatmap
  - An ROC-AUC curve with shaded fill
  - A full Classification Report as a styled, color-gradient dataframe
- **Priority:** Critical

### FR-11 — Random Transaction Prediction
- **ID:** FR-11
- **Description:** The system shall fetch a random transaction from the original dataset, scale its `Time` and `Amount` features using the pre-fitted scalers, predict the class, display the fraud probability, and compare the prediction to the actual label.
- **Priority:** High

### FR-12 — Manual Input Prediction
- **ID:** FR-12
- **Description:** The system shall provide a form accepting `Time`, `Amount`, and `V1–V28` feature values. On submission, it shall scale the inputs and return a prediction with a fraud probability score.
- **Priority:** High

### FR-13 — Navigation
- **ID:** FR-13
- **Description:** The system shall provide a sidebar with radio-button navigation between the four pages: Overview, Preprocessing, Model Evaluation, and Predict.
- **Priority:** High

---

## 4. Non-Functional Requirements

### NFR-01 — Performance
- The application shall load the dataset and train both models within **90 seconds** on first launch on a standard consumer laptop.
- All subsequent page navigations shall respond within **2 seconds** due to caching.

### NFR-02 — Usability
- The UI shall use a dark-mode theme with consistent typography (Inter font), gradient cards, and clearly labeled navigation.
- All charts shall include axis labels and titles.

### NFR-03 — Reliability
- The system shall handle missing dataset files gracefully with an informative error message rather than a raw Python traceback.
- Model training shall use `random_state=42` throughout to ensure reproducible results.

### NFR-04 — Maintainability
- All preprocessing (scaling, balancing) shall be encapsulated in cached functions for clear separation from UI code.
- The application shall follow a single-file modular structure (`app.py`) for academic simplicity.

### NFR-05 — Portability
- The system shall run on any OS supporting Python 3.9+ and a modern web browser without OS-specific dependencies.

### NFR-06 — Security
- No user data is stored, transmitted, or persisted. All computation is done in-session memory only.

---

## 5. System Architecture

```
┌──────────────────────────────────────────────────────┐
│                  STREAMLIT FRONTEND                  │
│  Sidebar Navigation │ Pages: Overview / Pre / Eval / Predict │
└───────────────────────────┬──────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────┐
│               DATA & CACHING LAYER                   │
│  @st.cache_data   →  load_data()                     │
│  @st.cache_resource → preprocess_data(), train_models()│
└───────────────────────────┬──────────────────────────┘
                            │
          ┌─────────────────┼─────────────────┐
          ▼                 ▼                 ▼
   ┌─────────────┐  ┌──────────────┐  ┌─────────────┐
   │  Pandas /   │  │  Scikit-Learn│  │ Matplotlib  │
   │  NumPy      │  │  LR + RF     │  │ Seaborn     │
   │  (Data)     │  │  (Models)    │  │ (Charts)    │
   └─────────────┘  └──────────────┘  └─────────────┘
```

### Data Flow
1. `creditcard.csv` → `load_data()` → raw DataFrame (284,807 rows)
2. raw DataFrame → `preprocess_data()` → balanced DataFrame (984 rows, 50/50)
3. balanced DataFrame → `train_test_split` → X_train, X_test, y_train, y_test
4. X_train, y_train → `train_models()` → `lr_model`, `rf_model`
5. User input (random / manual) → scaler → model → prediction + probability

---

## 6. Data Requirements

### 6.1 Input Dataset

| Property | Value |
|---|---|
| **Filename** | `creditcard.csv` |
| **Format** | Comma-Separated Values (CSV) |
| **Size** | ~150 MB |
| **Rows** | 284,807 |
| **Columns** | 31 |
| **Target Column** | `Class` (0 = Valid, 1 = Fraud) |
| **Fraud Samples** | 492 (0.172%) |
| **Valid Samples** | 284,315 (99.828%) |

### 6.2 Feature Description

| Feature | Type | Description |
|---|---|---|
| `Time` | Float | Seconds elapsed since first transaction in dataset |
| `V1–V28` | Float | PCA-transformed, anonymized transaction features |
| `Amount` | Float | Transaction value in Euros |
| `Class` | Integer (0/1) | Fraud label (target variable) |

### 6.3 Data Quality Assumptions
- The dataset contains **no null/missing values**.
- All `V1–V28` features are already PCA-transformed by the dataset provider.
- `Time` and `Amount` are the only features requiring normalization.

---

## 7. External Interface Requirements

### 7.1 User Interface
- Web-based dashboard accessible via `localhost:8501`
- Dark-mode color scheme with purple/blue gradient accents
- Responsive layout using Streamlit's column system
- Four distinct pages accessible via sidebar radio buttons

### 7.2 Software Interfaces

| Library | Version (min) | Purpose |
|---|---|---|
| `streamlit` | 1.32.0 | Web app framework |
| `pandas` | 2.0.0 | Data manipulation |
| `numpy` | 1.26.0 | Numerical computation |
| `scikit-learn` | 1.4.0 | ML models & metrics |
| `matplotlib` | 3.8.0 | Chart rendering |
| `seaborn` | 0.13.0 | Statistical charts |

### 7.3 Hardware Interfaces
- No special hardware required.
- Standard consumer laptop/desktop (x86-64, 4GB+ RAM).

---

## 8. Constraints & Assumptions

### Constraints
- **C-01:** The dataset (`creditcard.csv`) must be manually placed in the project directory; it is not auto-downloaded.
- **C-02:** All ML processing runs synchronously on the local CPU; GPU acceleration is not utilized.
- **C-03:** The undersampling approach reduces the training set to 984 rows, which is a deliberate trade-off for class balance.
- **C-04:** PCA features V1–V28 are anonymized and cannot be reverse-engineered to real transaction attributes.

### Assumptions
- **A-01:** The user has Python 3.9+ and a working `pip` installation.
- **A-02:** The system is used in a local development environment, not a multi-user production server.
- **A-03:** The dataset structure (column names and types) matches the Kaggle source exactly.
- **A-04:** The scaler fitted on the training set is appropriate for transforming manually entered prediction inputs.

---

## 9. Appendix

### 9.1 Key Algorithmic Choices

| Decision | Choice | Rationale |
|---|---|---|
| Imbalance handling | Random Undersampling | Simple, fast, avoids synthetic data artifacts |
| Baseline model | Logistic Regression | Highly interpretable; strong baseline for binary classification |
| Primary model | Random Forest | Handles non-linear boundaries; robust to noise; high AUC |
| Primary metric | ROC-AUC + Recall | Accuracy is misleading on imbalanced data; recall minimizes missed frauds |
| Scaling method | StandardScaler | Normalizes range of `Time` and `Amount` to match V1–V28 scale |

### 9.2 Glossary

- **False Negative (FN):** A fraudulent transaction classified as valid — the most costly error type.
- **False Positive (FP):** A valid transaction flagged as fraudulent — causes customer inconvenience.
- **Recall (Sensitivity):** `TP / (TP + FN)` — primary optimization goal to minimize missed fraud.
- **ROC-AUC:** Measures model discrimination across all classification thresholds; 1.0 = perfect.
- **Random Undersampling:** Randomly removing majority-class samples to achieve class balance.

### 9.3 Future Enhancements

| Enhancement | Description |
|---|---|
| SMOTE | Oversample the minority class synthetically instead of undersampling |
| Model Persistence | Save/load models with `joblib` to avoid retraining on every app restart |
| SHAP Explainability | Show which features drove each individual prediction |
| Cloud Deployment | Host on Streamlit Community Cloud or AWS for public access |
| Threshold Control | Let users adjust the decision threshold (default 0.5) via a slider |
| Deep Learning | Autoencoder-based anomaly detection as a third model option |
