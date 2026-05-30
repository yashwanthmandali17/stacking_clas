import streamlit as st
import pandas as pd
import os
from src.data_preprocessing import preprocess_data
from src.model_training import build_stacking_model
from src.evaluation import evaluate_model
from src.prediction import make_prediction
from src.visualization import (
    plot_default_distribution,
    plot_interest_rate_by_grade,
    plot_default_rate_by_grade,
    plot_income_vs_dti,
    plot_heatmap,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_probability_histogram,
)

# ── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Default Stacking Classifier",
    page_icon="💳",
    layout="wide",
)

st.title("💳 Loan Default Stacking Classifier Dashboard")
st.markdown("---")

# ── PATH RESOLUTION ────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "loans.csv")


@st.cache_data
def load_data(path):
    return pd.read_csv(path)


@st.cache_resource
def train_model(data_path):
    """Train the stacking classifier at runtime — no pickle file needed."""
    df = pd.read_csv(data_path)
    X_train, _, y_train, _, _ = preprocess_data(df)
    model = build_stacking_model()
    model.fit(X_train, y_train)
    return model


if not os.path.exists(DATA_PATH):
    st.error("⚠️  Setup Incomplete! `data/loans.csv` not found.")
    st.stop()

df = load_data(DATA_PATH)

with st.spinner("🔧 Training stacking model on first load — this takes ~60 seconds…"):
    model = train_model(DATA_PATH)

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
st.sidebar.header("🎯 Pipeline Navigation")
page = st.sidebar.radio(
    "Go To:",
    [
        "Dataset Summary",
        "Exploratory Data Analysis",
        "Model Performance Evaluation",
        "Predict Loan Default",
    ],
)

# ══════════════════════════════════════════════════════════════════════════════
# 1 · DATASET SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
if page == "Dataset Summary":
    st.header("🗃️ Dataset Overview")
    st.dataframe(df, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Dataset Dimensions")
        st.info(f"Records: **{df.shape[0]}** | Features: **{df.shape[1]}**")
    with col2:
        st.subheader("Default Rate")
        rate = df["Default"].mean()
        st.info(f"Default: **{rate:.1%}** | Non-Default: **{1-rate:.1%}**")
    with col3:
        st.subheader("Missing Values")
        st.write(df.isnull().sum())

    st.subheader("Statistical Profiles")
    st.dataframe(df.describe(), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# 2 · EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Exploratory Data Analysis":
    st.header("📊 Interactive Classification EDA")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_default_distribution(df),     use_container_width=True)
        st.plotly_chart(plot_default_rate_by_grade(df),    use_container_width=True)
    with col2:
        st.plotly_chart(plot_interest_rate_by_grade(df),   use_container_width=True)
        st.plotly_chart(plot_income_vs_dti(df),            use_container_width=True)

    st.markdown("---")
    st.plotly_chart(plot_heatmap(df), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# 3 · MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Performance Evaluation":
    st.header("⚡ Stacking Classifier Performance Metrics")

    _, X_test, _, y_test, _ = preprocess_data(df)
    metrics, y_test_arr, y_pred, y_prob, cm, report = evaluate_model(model, X_test, y_test)

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("✅ Accuracy",  f"{metrics['accuracy']:.4f}")
        st.caption("Overall correct predictions.")
    with col2:
        st.metric("🎯 Precision", f"{metrics['precision']:.4f}")
        st.caption("Of predicted defaults, how many were real.")
    with col3:
        st.metric("🔍 Recall",    f"{metrics['recall']:.4f}")
        st.caption("Of actual defaults, how many we caught.")
    with col4:
        st.metric("⚖️ F1 Score",  f"{metrics['f1']:.4f}")
        st.caption("Harmonic mean of precision & recall.")
    with col5:
        st.metric("📈 ROC-AUC",   f"{metrics['roc_auc']:.4f}")
        st.caption("Discriminative power across all thresholds.")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_confusion_matrix(cm),                    use_container_width=True)
    with col2:
        st.plotly_chart(plot_roc_curve(y_test_arr, y_prob),           use_container_width=True)

    st.plotly_chart(plot_probability_histogram(y_test_arr, y_prob),   use_container_width=True)

    st.markdown("---")
    st.subheader("📋 Full Classification Report")
    st.code(report, language="text")

# ══════════════════════════════════════════════════════════════════════════════
# 4 · PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Predict Loan Default":
    st.header("🔮 Loan Default Risk Predictor")
    st.write("Enter applicant and loan details to assess default risk.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("💰 Loan Details")
        loan_amount   = st.slider("Loan Amount ($)", 2000, 40000, 12000, step=500)
        loan_term     = st.selectbox("Loan Term (months)", [36, 60])
        loan_grade    = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E"])
        loan_purpose  = st.selectbox("Loan Purpose", sorted(["Home Improvement", "Debt Consolidation", "Business", "Education", "Medical", "Auto", "Vacation"]))

        # Auto-compute installment
        interest_rate = st.slider("Interest Rate (%)", 5.0, 29.0, 12.0, step=0.25)
        monthly_rate  = interest_rate / 100 / 12
        installment   = round((loan_amount * monthly_rate) / (1 - (1 + monthly_rate) ** (-loan_term)), 2)
        st.info(f"📅 Estimated Monthly Installment: **${installment:,.2f}**")

    with col2:
        st.subheader("👤 Applicant Profile")
        annual_income    = st.number_input("Annual Income ($)", 20000, 300000, 65000, step=1000)
        credit_score     = st.slider("Credit Score", 580, 850, 700)
        dti              = st.slider("Debt-to-Income Ratio (%)", 0.0, 40.0, 15.0, step=0.5)
        employment_length = st.selectbox("Employment Length", ["< 1 year", "1-3 years", "4-6 years", "7-10 years", "10+ years"])

    with col3:
        st.subheader("📋 Credit History")
        home_ownership = st.selectbox("Home Ownership", ["MORTGAGE", "OWN", "RENT"])
        open_accounts  = st.slider("Open Accounts", 2, 24, 8)
        derog_marks    = st.selectbox("Derogatory Marks", [0, 1, 2, 3, 4])
        inquiries_6m   = st.slider("Credit Inquiries (Last 6 Months)", 0, 8, 1)

    st.markdown("---")

    if st.button("🔍 Assess Default Risk", use_container_width=True):
        result = make_prediction(
            model,
            loan_amount=loan_amount,
            loan_term=loan_term,
            interest_rate=interest_rate,
            installment=installment,
            annual_income=float(annual_income),
            dti=dti,
            credit_score=credit_score,
            open_accounts=open_accounts,
            derog_marks=int(derog_marks),
            inquiries_6m=inquiries_6m,
            loan_grade=loan_grade,
            loan_purpose=loan_purpose,
            employment_length=employment_length,
            home_ownership=home_ownership,
        )

        st.subheader("Stacking Classifier Result")
        prob = result["probability"]

        if result["label"] == "Default":
            st.error(f"⚠️ Prediction: **{result['label']}**  |  {result['risk_level']}")
        else:
            st.success(f"✅ Prediction: **{result['label']}**  |  {result['risk_level']}")

        st.metric("Default Probability", f"{prob:.1%}")
        st.progress(prob)
        st.caption("Probability threshold: 0.50. Scores above this are flagged as likely default.")
