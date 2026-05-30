# 🛡️ Credit Card Fraud Detection

> An end-to-end Machine Learning web application for detecting fraudulent credit card transactions in real-time, built with Python and Streamlit.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Running the Application](#running-the-application)
- [Application Pages](#application-pages)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Model Performance](#model-performance)
- [Screenshots](#screenshots)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## 📖 Overview

Credit card fraud is one of the most significant financial crimes, costing billions of dollars globally each year. This project addresses the challenge of detecting fraudulent transactions using supervised machine learning on a **highly imbalanced real-world dataset**.

The system provides:
- An interactive **Streamlit dashboard** to explore data, evaluate models, and run live predictions.
- Two trained classifiers: **Logistic Regression** and **Random Forest**.
- Techniques to handle **severe class imbalance** (0.172% fraud rate).
- A **real-time prediction interface** supporting both random and manually entered transactions.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📊 **Data Overview** | Dataset statistics, class distribution charts, transaction amount histograms, and feature correlation plots |
| ⚙️ **Preprocessing** | Visual before/after comparison of class balancing via random undersampling |
| 🤖 **Model Evaluation** | Accuracy, Precision, Recall, ROC-AUC, Confusion Matrix, and full Classification Report |
| 🔮 **Real-Time Prediction** | Predict on a random transaction OR enter custom values manually |
| 🎨 **Premium UI** | Dark-mode dashboard with glassmorphism cards, gradient badges, and smooth hover animations |

---

## 📦 Dataset

- **Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) by ULB Machine Learning Group
- **Filename:** `creditcard.csv`
- **Size:** ~150 MB
- **Rows:** 284,807 transactions
- **Columns:** 31 features

| Column | Description |
|---|---|
| `Time` | Seconds elapsed since the first transaction |
| `V1 – V28` | PCA-transformed anonymized features |
| `Amount` | Transaction amount in Euros |
| `Class` | Target label: `0` = Valid, `1` = Fraud |

> ⚠️ **The dataset is NOT included in this repository** due to its size (~150 MB). Download it from the Kaggle link above and place `creditcard.csv` in the root project directory before running.

---

## 🛠️ Tech Stack

| Technology | Role |
|---|---|
| **Python 3.9+** | Core programming language |
| **Streamlit** | Interactive web dashboard framework |
| **Pandas** | Data loading, manipulation, and analysis |
| **NumPy** | Numerical operations |
| **Scikit-Learn** | ML models, preprocessing, and evaluation metrics |
| **Matplotlib** | Low-level plotting |
| **Seaborn** | Statistical data visualization (confusion matrix heatmap) |

---

## 📁 Project Structure

```
CC fraud detection/
│
├── app.py                    # Main Streamlit application (all pages & logic)
├── creditcard.csv            # Dataset (download separately from Kaggle)
├── requirements.txt          # Python package dependencies
├── README.md                 # This file
├── SRS.md                    # Software Requirements Specification
├── Implementation.md         # Technical implementation reference
├── Project_Plan_Structure.md # Project report structure guide
└── .venv/                    # Python virtual environment (auto-generated)
```

---

## ⚙️ Installation & Setup

### Prerequisites

- Python **3.9 or higher** installed on your system
- `pip` package manager

### Step 1 — Clone or Download the Project

```bash
# If using git
git clone <your-repo-url>
cd "CC fraud detection"

# Or simply navigate to the project folder
cd "C:\Users\HP\Desktop\CC fraud detection"
```

### Step 2 — Create a Virtual Environment

```bash
# Windows
python -m venv .venv

# macOS / Linux
python3 -m venv .venv
```

### Step 3 — Activate the Virtual Environment

```bash
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Windows (Command Prompt)
.\.venv\Scripts\activate.bat

# macOS / Linux
source .venv/bin/activate
```

### Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5 — Download the Dataset

1. Go to [https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Download `creditcard.csv`
3. Place it in the **root of the project directory** (same folder as `app.py`)

---

## 🚀 Running the Application

With your virtual environment activated and dataset in place, run:

```bash
streamlit run app.py
```

The app will automatically open in your browser at `http://localhost:8501`.

> 💡 **First Launch Note:** The app will take ~30–60 seconds on first load to process the 150MB dataset and train both models. Subsequent page navigations are instant due to Streamlit's caching.

---

## 📄 Application Pages

### 1. 📊 Overview
- Key dataset statistics in metric cards (total transactions, fraud count, fraud rate)
- **Class Distribution** bar chart — visualizes the extreme imbalance (492 fraud vs 284,315 valid)
- **Transaction Amount Distribution** histogram
- **Feature Correlation** horizontal bar chart (V1–V28, Time, Amount vs. Class)

### 2. ⚙️ Preprocessing
- Step-by-step explanation of the preprocessing pipeline
- Side-by-side bar charts showing dataset **before** and **after** random undersampling
- Preview of the balanced training dataset (first 10 rows)

### 3. 🤖 Model Evaluation
- Select between **Logistic Regression** or **Random Forest Classifier**
- Live metric cards: Accuracy, Fraud Precision, Fraud Recall, ROC-AUC
- **Confusion Matrix** heatmap (seaborn)
- **ROC-AUC Curve** with shaded area under the curve
- **Detailed Classification Report** table with gradient highlighting

### 4. 🔮 Predict
- **Random Transaction Tab:** Fetches a transaction from the original dataset, scales it automatically, and shows the prediction vs. the actual label
- **Manual Input Tab:** Enter `Time`, `Amount`, and all 28 PCA features (V1–V28) manually to get a real-time fraud prediction with probability score

---

## 🧠 Machine Learning Pipeline

```
Raw Data (creditcard.csv)
        │
        ▼
  Feature Scaling
  ┌─────────────────────────────────────┐
  │  StandardScaler on Time & Amount    │
  └─────────────────────────────────────┘
        │
        ▼
  Class Balancing
  ┌─────────────────────────────────────┐
  │  Random Undersampling               │
  │  284,315 valid → 492 valid          │
  │  Result: 984 rows (50/50 split)     │
  └─────────────────────────────────────┘
        │
        ▼
  Train / Test Split  (80% / 20%)
        │
        ├──────────────────┐
        ▼                  ▼
  Logistic Regression   Random Forest (100 trees)
        │                  │
        └──────────────────┘
                │
                ▼
  Evaluation: Confusion Matrix, ROC-AUC,
              Precision, Recall, F1-Score
```

---

## 📈 Model Performance

> Results are computed on the 20% held-out test set from the balanced dataset.

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| **Accuracy** | ~94–96% | ~96–99% |
| **Fraud Precision** | ~93–95% | ~96–99% |
| **Fraud Recall** | ~93–97% | ~95–99% |
| **ROC-AUC** | ~0.97–0.98 | ~0.98–1.00 |

> 📝 Exact values vary slightly per run due to random sampling. Random Forest consistently outperforms Logistic Regression.

---

## 🔮 Future Improvements

- [ ] **SMOTE (Oversampling):** Replace undersampling with Synthetic Minority Over-sampling Technique to avoid data loss
- [ ] **Deep Learning:** Implement Autoencoders or LSTM networks for anomaly detection
- [ ] **Model Persistence:** Save trained models with `joblib` so they don't retrain on every restart
- [ ] **Cloud Deployment:** Deploy to Streamlit Community Cloud, AWS, or Heroku for public access
- [ ] **Explainability:** Integrate SHAP values to explain individual predictions
- [ ] **Threshold Tuning:** Allow users to adjust the classification decision threshold to balance precision/recall trade-offs

---

## 📄 License

This project is intended for **academic and educational purposes only**.

Dataset credit: [ULB Machine Learning Group](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi.

---

*Built with ❤️ using Python · Streamlit · Scikit-Learn*
