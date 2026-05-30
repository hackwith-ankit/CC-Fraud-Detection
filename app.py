import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
import os

st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide", page_icon="🛡️")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.5rem; padding-bottom: 1rem; max-width: 1200px; }

.hero-banner {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    border-radius: 18px; padding: 2.5rem 2rem; margin-bottom: 2rem;
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.hero-banner h1 { color: #fff; font-size: 2.2rem; font-weight: 800; margin: 0 0 0.5rem 0; }
.hero-banner p { color: rgba(255,255,255,0.7); font-size: 1rem; margin: 0; line-height: 1.6; }
.hero-badge {
    display: inline-block; background: linear-gradient(135deg, #6c63ff, #3b82f6);
    color: #fff; padding: 4px 14px; border-radius: 20px; font-size: 0.75rem;
    font-weight: 600; margin-bottom: 0.8rem; letter-spacing: 1px; text-transform: uppercase;
}

.metric-card {
    border-radius: 14px; padding: 1.4rem 1.2rem; text-align: center;
    border: 1px solid rgba(255,255,255,0.06);
    box-shadow: 0 4px 15px rgba(0,0,0,0.15);
}
.metric-card.purple { background: linear-gradient(135deg, #667eea, #764ba2); }
.metric-card.teal   { background: linear-gradient(135deg, #11998e, #38ef7d); }
.metric-card.orange { background: linear-gradient(135deg, #f093fb, #f5576c); }
.metric-card.blue   { background: linear-gradient(135deg, #4facfe, #00f2fe); }
.metric-card .metric-value { font-size: 2rem; font-weight: 800; color: #fff; }
.metric-card .metric-label { font-size: 0.8rem; color: rgba(255,255,255,0.85); font-weight: 500; margin-top: 4px; }

.section-title {
    font-size: 1.4rem; font-weight: 700; margin: 2rem 0 1rem 0;
    padding-bottom: 0.5rem; border-bottom: 3px solid #6c63ff;
    display: inline-block;
}

.styled-container {
    background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px; padding: 1.5rem; margin-bottom: 1rem;
    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
}

.prediction-box {
    border-radius: 14px; padding: 1.8rem; text-align: center; margin: 1rem 0;
}
.prediction-box.fraud {
    background: linear-gradient(135deg, #ff416c, #ff4b2b);
    border: 1px solid rgba(255,65,108,0.4);
}
.prediction-box.valid {
    background: linear-gradient(135deg, #11998e, #38ef7d);
    border: 1px solid rgba(17,153,142,0.4);
}
.prediction-box .pred-icon { font-size: 2.5rem; }
.prediction-box .pred-label { font-size: 1.3rem; font-weight: 700; color: #fff; margin: 0.3rem 0; }
.prediction-box .pred-prob { font-size: 0.9rem; color: rgba(255,255,255,0.85); }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e, #16213e);
    min-width: 280px;
}
section[data-testid="stSidebar"] .block-container { padding-top: 2rem; }

section[data-testid="stSidebar"] [data-testid="stRadio"] > div { gap: 0.25rem; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px;
    padding: 0.7rem 1rem !important;
    color: #ccc !important;
    font-size: 1rem !important;
    font-weight: 500 !important;
    transition: all 0.25s ease;
    cursor: pointer;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(108,99,255,0.15);
    border-color: rgba(108,99,255,0.4);
    color: #fff !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"],
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: linear-gradient(135deg, #6c63ff, #3b82f6) !important;
    border-color: transparent !important;
    color: #fff !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 15px rgba(108,99,255,0.35);
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label p { margin: 0; }

header[data-testid="stHeader"] { background: transparent; }

.stButton > button {
    background: linear-gradient(135deg, #6c63ff, #3b82f6) !important;
    color: white !important; border: none !important; border-radius: 10px !important;
    padding: 0.6rem 2rem !important; font-weight: 600 !important;
    font-size: 1rem !important; transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(108,99,255,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(108,99,255,0.5) !important;
}
</style>
""", unsafe_allow_html=True)

plt.rcParams.update({
    'figure.facecolor': '#0e1117', 'axes.facecolor': '#0e1117',
    'axes.edgecolor': '#333', 'axes.labelcolor': '#ccc',
    'text.color': '#ccc', 'xtick.color': '#aaa', 'ytick.color': '#aaa',
    'grid.color': '#222', 'grid.alpha': 0.4,
    'font.family': 'sans-serif', 'font.size': 11,
})

with st.sidebar:
    st.markdown("""<div style='text-align:center; padding: 1rem 0 0.5rem 0;'>
        <span style='font-size:2.2rem;'>🛡️</span>
        <h2 style='color:#fff; margin:0.3rem 0 0 0; font-size:1.3rem; font-weight:800; letter-spacing:0.5px;'>Fraud Detection</h2>
        <p style='color:rgba(255,255,255,0.45); font-size:0.75rem; margin:0;'>ML Dashboard</p>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("Navigate", [
        "📊 Overview",
        "⚙️ Preprocessing",
        "🤖 Model Evaluation",
        "🔮 Predict"
    ], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown(
        "This project uses **Logistic Regression** and **Random Forest** "
        "to detect fraudulent credit card transactions on a highly imbalanced dataset."
    )
    st.markdown("---")
    st.caption("Built with Streamlit · Scikit-Learn")

DATA_PATH = 'creditcard.csv'

@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)

df = load_data()

if df is None:
    st.markdown("""
    <div class="hero-banner">
        <h1>🛡️ Credit Card Fraud Detection</h1>
        <p>Dataset not found. Please place <code>creditcard.csv</code> in the project directory.</p>
    </div>
    """, unsafe_allow_html=True)
    st.info("Download from Kaggle: [Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)")
    st.stop()

@st.cache_resource
def preprocess_data(data):
    scaler_amount = StandardScaler()
    scaler_time = StandardScaler()
    df_s = data.copy()
    df_s['Amount'] = scaler_amount.fit_transform(df_s['Amount'].values.reshape(-1, 1))
    df_s['Time'] = scaler_time.fit_transform(df_s['Time'].values.reshape(-1, 1))
    fraud = df_s[df_s['Class'] == 1]
    valid = df_s[df_s['Class'] == 0].sample(n=len(fraud), random_state=42)
    balanced = pd.concat([fraud, valid]).sample(frac=1, random_state=42).reset_index(drop=True)
    return balanced, scaler_amount, scaler_time

balanced_df, scaler_amount, scaler_time = preprocess_data(df)

X = balanced_df.drop('Class', axis=1)
y = balanced_df['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

@st.cache_resource
def train_models(_Xtr, _ytr):
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(_Xtr, _ytr)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(_Xtr, _ytr)
    return lr, rf

lr_model, rf_model = train_models(X_train, y_train)

if page == "📊 Overview":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-badge">Machine Learning Dashboard</div>
        <h1>🛡️ Credit Card Fraud Detection</h1>
        <p>An interactive ML pipeline for detecting fraudulent transactions using advanced classification algorithms on real-world European cardholder data.</p>
    </div>
    """, unsafe_allow_html=True)

    total = len(df)
    n_fraud = int(df['Class'].sum())
    n_valid = total - n_fraud
    fraud_pct = n_fraud / total * 100
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card purple"><div class="metric-value">{total:,}</div><div class="metric-label">Total Transactions</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card teal"><div class="metric-value">{n_valid:,}</div><div class="metric-label">Valid Transactions</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card orange"><div class="metric-value">{n_fraud:,}</div><div class="metric-label">Fraudulent Transactions</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card blue"><div class="metric-value">{fraud_pct:.3f}%</div><div class="metric-label">Fraud Rate</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">📊 Exploratory Data Analysis</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="styled-container">', unsafe_allow_html=True)
        st.markdown("#### Class Distribution")
        cc = df['Class'].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(['Valid (0)', 'Fraud (1)'], cc.values, color=['#38ef7d', '#ff416c'], edgecolor='none', width=0.5, zorder=3)
        ax.grid(axis='y', zorder=0)
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2000, f'{int(b.get_height()):,}', ha='center', va='bottom', fontweight='bold', color='#eee')
        ax.set_ylabel("Count")
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="styled-container">', unsafe_allow_html=True)
        st.markdown("#### Transaction Amount Distribution")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.hist(df[df['Amount'] < 500]['Amount'], bins=60, color='#667eea', edgecolor='none', alpha=0.85, zorder=3)
        ax2.set_xlabel("Amount ($)")
        ax2.set_ylabel("Frequency")
        ax2.grid(axis='y', zorder=0)
        plt.tight_layout()
        st.pyplot(fig2)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="styled-container">', unsafe_allow_html=True)
    st.markdown("#### Feature Correlation with Fraud Class")
    corr = df.corr()['Class'].drop('Class').sort_values()
    fig3, ax3 = plt.subplots(figsize=(12, 4))
    colors = ['#ff416c' if v < 0 else '#38ef7d' for v in corr.values]
    ax3.barh(corr.index, corr.values, color=colors, edgecolor='none', height=0.7)
    ax3.set_xlabel("Correlation Coefficient")
    ax3.axvline(x=0, color='#555', linewidth=0.8)
    plt.tight_layout()
    st.pyplot(fig3)
    st.markdown('</div>', unsafe_allow_html=True)


elif page == "⚙️ Preprocessing":
    st.markdown('<div class="section-title">⚙️ Data Preprocessing</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="styled-container">
        <h4>Pipeline Steps</h4>
        <ol>
            <li><strong>Feature Scaling</strong> — <code>StandardScaler</code> applied to <code>Time</code> and <code>Amount</code> columns.</li>
            <li><strong>Random Undersampling</strong> — Majority class (valid) is down-sampled to match the minority class (fraud), creating a 50/50 balanced dataset.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Before: Raw Distribution")
        raw_c = df['Class'].value_counts()
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(['Valid', 'Fraud'], raw_c.values, color=['#4facfe', '#f5576c'], width=0.45, zorder=3)
        ax.grid(axis='y', zorder=0)
        for i, v in enumerate(raw_c.values):
            ax.text(i, v + 1000, f'{v:,}', ha='center', fontweight='bold', color='#eee')
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.markdown("#### After: Balanced Distribution")
        bal_c = balanced_df['Class'].value_counts()
        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        ax2.bar(['Valid', 'Fraud'], bal_c.values, color=['#4facfe', '#f5576c'], width=0.45, zorder=3)
        ax2.grid(axis='y', zorder=0)
        for i, v in enumerate(bal_c.values):
            ax2.text(i, v + 5, f'{v:,}', ha='center', fontweight='bold', color='#eee')
        plt.tight_layout()
        st.pyplot(fig2)

    st.markdown("#### Preprocessed Data Preview")
    st.dataframe(balanced_df.head(10), use_container_width=True)


elif page == "🤖 Model Evaluation":
    st.markdown('<div class="section-title">🤖 Model Training & Evaluation</div>', unsafe_allow_html=True)

    model_choice = st.selectbox("Select Model", ["Logistic Regression", "Random Forest Classifier"])
    model = lr_model if model_choice == "Logistic Regression" else rf_model
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, target_names=['Valid', 'Fraud'], output_dict=True)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f'<div class="metric-card purple"><div class="metric-value">{report["accuracy"]:.1%}</div><div class="metric-label">Accuracy</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card teal"><div class="metric-value">{report["Fraud"]["precision"]:.1%}</div><div class="metric-label">Fraud Precision</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card orange"><div class="metric-value">{report["Fraud"]["recall"]:.1%}</div><div class="metric-label">Fraud Recall</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-card blue"><div class="metric-value">{roc_auc:.3f}</div><div class="metric-label">ROC-AUC</div></div>', unsafe_allow_html=True)

    st.markdown("")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="styled-container">', unsafe_allow_html=True)
        st.markdown("#### Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='magma', cbar=False, ax=ax,
                    annot_kws={"size": 18, "weight": "bold"},
                    xticklabels=['Valid', 'Fraud'], yticklabels=['Valid', 'Fraud'],
                    linewidths=2, linecolor='#0e1117')
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="styled-container">', unsafe_allow_html=True)
        st.markdown("#### ROC-AUC Curve")
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        ax2.fill_between(fpr, tpr, alpha=0.15, color='#6c63ff')
        ax2.plot(fpr, tpr, color='#6c63ff', lw=2.5, label=f'AUC = {roc_auc:.3f}')
        ax2.plot([0, 1], [0, 1], '--', color='#555', lw=1)
        ax2.set_xlabel('False Positive Rate')
        ax2.set_ylabel('True Positive Rate')
        ax2.legend(loc='lower right', fontsize=11)
        ax2.set_xlim([0, 1]); ax2.set_ylim([0, 1.02])
        plt.tight_layout()
        st.pyplot(fig2)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("#### Detailed Classification Report")
    rdf = pd.DataFrame(report).transpose()
    st.dataframe(rdf.style.format("{:.3f}").background_gradient(cmap='viridis', subset=['precision', 'recall', 'f1-score']), use_container_width=True)


elif page == "🔮 Predict":
    st.markdown('<div class="section-title">🔮 Real-Time Prediction Simulation</div>', unsafe_allow_html=True)

    pred_model_choice = st.selectbox("Model to use", ["Logistic Regression", "Random Forest Classifier"], key="pred_model")
    pred_model = lr_model if pred_model_choice == "Logistic Regression" else rf_model

    tab_random, tab_manual = st.tabs(["🎲 Random Transaction", "✏️ Manual Input"])

    with tab_random:
        st.markdown("""
        <div class="styled-container">
            <p>Pick a <strong>random transaction</strong> from the original dataset, scale its features, and classify it.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("⚡ Fetch & Predict"):
            idx = np.random.randint(0, len(df))
            row = df.iloc[idx]
            actual = int(row['Class'])
            feats = row.drop('Class').copy()
            orig_amount = feats['Amount']

            feats['Amount'] = scaler_amount.transform([[feats['Amount']]])[0][0]
            feats['Time'] = scaler_time.transform([[feats['Time']]])[0][0]

            arr = feats.values.reshape(1, -1)
            prediction = pred_model.predict(arr)[0]
            prob = pred_model.predict_proba(arr)[0][1]

            st.markdown("#### 📋 Transaction Details")
            d1, d2, d3 = st.columns(3)
            with d1:
                st.metric("Transaction Index", f"#{idx:,}")
            with d2:
                st.metric("Amount", f"${orig_amount:.2f}")
            with d3:
                st.metric("Actual Label", "🔴 Fraud" if actual == 1 else "🟢 Valid")

            if prediction == 1:
                st.markdown(f"""
                <div class="prediction-box fraud">
                    <div class="pred-icon">🚨</div>
                    <div class="pred-label">FRAUD DETECTED</div>
                    <div class="pred-prob">Fraud Probability: {prob:.2%}</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="prediction-box valid">
                    <div class="pred-icon">✅</div>
                    <div class="pred-label">VALID TRANSACTION</div>
                    <div class="pred-prob">Fraud Probability: {prob:.2%}</div>
                </div>""", unsafe_allow_html=True)

            if prediction == actual:
                st.success("✔️ The model's prediction was **CORRECT**.")
            else:
                st.warning("⚠️ The model's prediction was **INCORRECT**.")

    with tab_manual:
        st.markdown("""
        <div class="styled-container">
            <p>Enter your own transaction data below. <strong>Time</strong> and <strong>Amount</strong> are in their original scale — they will be scaled automatically. <strong>V1–V28</strong> are PCA-transformed features.</p>
        </div>
        """, unsafe_allow_html=True)

        with st.form("manual_prediction_form"):
            col_t, col_a = st.columns(2)
            with col_t:
                input_time = st.number_input("Time (seconds since first transaction)", value=0.0, step=1.0, format="%.1f")
            with col_a:
                input_amount = st.number_input("Amount ($)", value=0.0, step=0.01, format="%.2f")

            st.markdown("#### PCA Features (V1 – V28)")
            v_features = {}
            cols = st.columns(4)
            for i in range(1, 29):
                with cols[(i - 1) % 4]:
                    v_features[f'V{i}'] = st.number_input(f"V{i}", value=0.0, step=0.01, format="%.4f", key=f"v{i}")

            submitted = st.form_submit_button("🔍 Predict Transaction")

        if submitted:
            scaled_time = scaler_time.transform([[input_time]])[0][0]
            scaled_amount = scaler_amount.transform([[input_amount]])[0][0]

            feature_values = [scaled_time]
            for i in range(1, 29):
                feature_values.append(v_features[f'V{i}'])
            feature_values.append(scaled_amount)

            arr = np.array(feature_values).reshape(1, -1)
            prediction = pred_model.predict(arr)[0]
            prob = pred_model.predict_proba(arr)[0][1]

            st.markdown("#### 📋 Input Summary")
            s1, s2 = st.columns(2)
            with s1:
                st.metric("Time", f"{input_time:.1f}s")
            with s2:
                st.metric("Amount", f"${input_amount:.2f}")

            if prediction == 1:
                st.markdown(f"""
                <div class="prediction-box fraud">
                    <div class="pred-icon">🚨</div>
                    <div class="pred-label">FRAUD DETECTED</div>
                    <div class="pred-prob">Fraud Probability: {prob:.2%}</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="prediction-box valid">
                    <div class="pred-icon">✅</div>
                    <div class="pred-label">VALID TRANSACTION</div>
                    <div class="pred-prob">Fraud Probability: {prob:.2%}</div>
                </div>""", unsafe_allow_html=True)
