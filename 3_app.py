import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fraud Detection & Drift Monitor", layout="wide")
st.title("Financial Fraud Detection & Concept Drift Monitor")

# Saved model aur reports load karein
bundle = joblib.load("models/fraud_bundle.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
feature_cols = bundle["features"]

drift_df = pd.read_csv("models/drift_report.csv")
samples_df = pd.read_csv("models/sample_transactions.csv")

tab1, tab2 = st.tabs(["Concept Drift & Performance", "Live Transaction Checker"])

with tab1:
    st.subheader("Time-Window Concept Drift Report")
    st.dataframe(drift_df, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.image("plots/drift_monitor.png", caption="Recall & Feature Drift Over Time")
    with col2:
        st.image("plots/pr_curve.png", caption="Precision-Recall Curve (Imbalanced Evaluation)")

with tab2:
    st.subheader("Test Transaction Fraud Prediction")
    sample_idx = st.selectbox(
        "Real Test Dataset se Transaction Select Karein (Row 1-5 Normal, Row 6-10 Fraud):",
        options=range(len(samples_df)),
        format_func=lambda i: f"Row {i + 1} | Actual: {'FRAUD' if samples_df.loc[i, 'Class'] == 1 else 'NORMAL'} | Amount: €{samples_df.loc[i, 'Amount']:.2f}",
    )

    row = samples_df.loc[sample_idx].copy()

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        amount = st.number_input("Transaction Amount (€)", value=float(row["Amount"]))
    with col_b:
        v14 = st.number_input("V14 (Top Fraud Indicator)", value=float(row["V14"]))
    with col_c:
        v17 = st.number_input("V17 (PCA Feature)", value=float(row["V17"]))

    if st.button("Predict Fraud Risk"):
        input_df = pd.DataFrame([row[feature_cols]])
        input_df["Amount"] = amount
        input_df["V14"] = v14
        input_df["V17"] = v17

        # Time aur Amount ko trained scaler se scale karein
        input_df[["Time", "Amount"]] = scaler.transform(input_df[["Time", "Amount"]])

        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]

        if pred == 1:
            st.error(f"ALERT: FRAUDULENT TRANSACTION DETECTED (Fraud Probability: {prob * 100:.2f}%)")
        else:
            st.success(f"SAFE: NORMAL TRANSACTION (Fraud Probability: {prob * 100:.2f}%)")