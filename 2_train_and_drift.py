import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# 1. Dataset load karke Time ke mutabiq sort karein
df = pd.read_csv("data/creditcard.csv").sort_values("Time").reset_index(drop=True)

# 2. Chronological Split (70% Past = Train, 30% Future = Live Monitoring)
split_idx = int(len(df) * 0.70)
train_df = df.iloc[:split_idx].copy()
test_df = df.iloc[split_idx:].copy()

# Streamlit live testing ke liye 10 real unscaled test rows save karein
samples = pd.concat([
    test_df[test_df["Class"] == 0].head(5),
    test_df[test_df["Class"] == 1].head(5),
]).reset_index(drop=True)
samples.to_csv("models/sample_transactions.csv", index=False)

# 3. Feature Scaling (Sirf train data par fit karein taake data leakage na ho)
scaler = StandardScaler()
train_df[["Time", "Amount"]] = scaler.fit_transform(train_df[["Time", "Amount"]])
test_df[["Time", "Amount"]] = scaler.transform(test_df[["Time", "Amount"]])

feature_cols = [c for c in train_df.columns if c != "Class"]
X_train, y_train = train_df[feature_cols], train_df["Class"]
X_test, y_test = test_df[feature_cols], test_df["Class"]

# 4. Classical ML Model (Imbalance ke liye class_weight='balanced')
print("Model training chal rahi hai...")
model = RandomForestClassifier(
    n_estimators=60,
    max_depth=12,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

# 5. Overall Evaluation
y_pred = model.predict(X_test)
y_probs = model.predict_proba(X_test)[:, 1]
prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_probs)
pr_auc = auc(rec_curve, prec_curve)

print("\n=== OVERALL TEST METRICS ===")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
print(f"PR-AUC:    {pr_auc:.4f}")

# 6. Concept Drift & Data Drift Monitoring (4 Sequential Time Windows)
baseline_recall = recall_score(y_test, y_pred)
baseline_v14 = X_train["V14"].mean()

num_windows = 4
win_size = len(X_test) // num_windows
drift_records = []

print("\n=== CONCEPT DRIFT MONITOR ===")
for i in range(num_windows):
    start = i * win_size
    end = len(X_test) if i == num_windows - 1 else (i + 1) * win_size

    Xb = X_test.iloc[start:end]
    yb = y_test.iloc[start:end]
    preds = model.predict(Xb)

    rec = recall_score(yb, preds, zero_division=0)
    prec = precision_score(yb, preds, zero_division=0)
    f1 = f1_score(yb, preds, zero_division=0)
    v14_shift = abs(Xb["V14"].mean() - baseline_v14)

    status = "DRIFT DETECTED" if (baseline_recall - rec) > 0.10 or v14_shift > 0.15 else "STABLE"
    drift_records.append({
        "Window": f"Window {i + 1}",
        "Transactions": len(Xb),
        "Actual_Frauds": int(yb.sum()),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1_Score": round(f1, 4),
        "V14_Shift": round(v14_shift, 4),
        "Status": status,
    })
    print(f"Window {i + 1} | Recall: {rec:.4f} | F1: {f1:.4f} | V14 Shift: {v14_shift:.4f} -> {status}")

drift_df = pd.DataFrame(drift_records)
drift_df.to_csv("models/drift_report.csv", index=False)

# 7. Model aur Scaler save karein
joblib.dump({"model": model, "scaler": scaler, "features": feature_cols}, "models/fraud_bundle.pkl")

# 8. Plots Save Karein (PR Curve + Drift Monitor)
plt.figure(figsize=(6, 4))
plt.plot(rec_curve, prec_curve, color="#2980b9", label=f"PR-AUC = {pr_auc:.4f}")
plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.tight_layout()
plt.savefig("plots/pr_curve.png")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
ax1.plot(drift_df["Window"], drift_df["Recall"], marker="o", color="#8e44ad", linewidth=2)
ax1.axhline(baseline_recall - 0.10, color="red", linestyle="--", label="Drift Alert Threshold")
ax1.set_ylabel("Recall")
ax1.set_title("Concept Drift Monitor Across Time Windows")
ax1.legend()

ax2.bar(drift_df["Window"], drift_df["V14_Shift"], color="#e67e22")
ax2.axhline(0.15, color="red", linestyle="--", label="Feature Shift Threshold")
ax2.set_ylabel("V14 Mean Shift")
ax2.legend()
plt.tight_layout()
plt.savefig("plots/drift_monitor.png")
print("\nModel aur charts successfully save ho gaye!")