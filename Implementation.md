# System Implementation Details

This document outlines the technical implementation details of the Credit Card Fraud Detection system. It is intended to serve as a technical reference for the architecture and code structure.

## 1. System Architecture
The application is built as a single-page interactive web dashboard using **Streamlit**. The backend operations (data processing and machine learning) are handled by **Scikit-Learn** and **Pandas**. 

The architecture follows a modular pipeline approach:
1. **Data Ingestion Layer**: Reads raw data from CSV and caches it in memory.
2. **Preprocessing Layer**: Handles scaling and class balancing.
3. **Modeling Layer**: Trains classifiers and generates evaluation metrics.
4. **Presentation Layer**: Streamlit UI rendering charts and accepting user inputs.

## 2. Data Ingestion & Caching
To ensure the web application remains responsive despite loading a massive dataset (~100MB, 284,807 rows), the data loading function is decorated with `@st.cache_data`.
@st.cache_data
def load_data():
    return pd.read_csv('creditcard.csv')
```
This ensures the dataset is loaded into RAM only once when the server starts, rather than reloading on every user interaction.

## 3. Data Preprocessing Pipeline
Credit card fraud datasets are inherently imbalanced (e.g., 99.8% valid, 0.2% fraud). The preprocessing pipeline takes the following steps to prepare the data for training:

### 3.1 Feature Scaling
The `Time` and `Amount` features are not transformed via PCA in the original dataset and possess vastly different scales compared to features V1-V28. 
* **Implementation:** `StandardScaler` from Scikit-Learn is applied to normalize these features to have a mean of 0 and a standard deviation of 1.

### 3.2 Random Undersampling
To prevent the Machine Learning models from overfitting to the majority class ("Valid" transactions), the dataset is balanced using Random Undersampling.
* **Implementation:**
  1. Isolate all fraudulent transactions ($N$ rows).
  2. Randomly sample exactly $N$ rows from the valid transactions.
  3. Concatenate both sets to form a perfectly balanced 50/50 dataset.
  4. Shuffle the resulting dataset to prevent order bias during training.

## 4. Machine Learning Models
The system implements two distinct classification algorithms to compare performance:

### 4.1 Logistic Regression
* **Purpose:** Acts as a strong baseline model for binary classification.
* **Hyperparameters:** `max_iter=1000` (increased from default to ensure convergence on the dataset).
* **Strengths:** Fast to train, highly interpretable, and less prone to overfitting on smaller, undersampled datasets.

### 4.2 Random Forest Classifier
* **Purpose:** A robust ensemble learning method capable of capturing complex, non-linear relationships between features.
* **Hyperparameters:** `n_estimators=100` (builds 100 decision trees), `random_state=42` (for reproducibility).
* **Strengths:** High accuracy and resistance to variance.

## 5. Evaluation Metrics
The implementation specifically avoids using standard "Accuracy" as a primary metric due to the initial class imbalance (though the training set is balanced, the goal is high fraud detection in the real world). 
The following metrics are implemented:
* **Confusion Matrix:** Extracted using `sklearn.metrics.confusion_matrix` and visualized via `seaborn.heatmap`.
* **ROC-AUC:** The Receiver Operating Characteristic curve and Area Under the Curve are calculated to measure the model's ability to distinguish between classes at various threshold settings.
* **Classification Report:** Generates Precision, Recall, and F1-Score. Focus is heavily placed on **Recall** (Sensitivity) to minimize False Negatives (missed frauds).

## 6. Real-Time Prediction Simulation
The final module of the implementation demonstrates the model in action.
* **Mechanism:** 
  1. A random transaction is fetched from the *original*, unbalanced dataframe.
  2. The features are isolated and scaled using the *previously fitted* `StandardScaler` objects from Phase 3 (preventing data leakage).
  3. The array is passed to the `model.predict()` function.
  4. The output is compared to the actual label to determine success or failure.
