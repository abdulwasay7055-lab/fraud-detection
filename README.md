# Financial Fraud Detection & Concept Drift Monitor

An end-to-end Classical Machine Learning system that detects fraudulent credit card transactions and monitors model performance over sequential time windows to detect **Concept Drift** and **Data Drift**.

## Dataset
- **Source:** Kaggle Credit Card Fraud Detection (`creditcard.csv` by ULB)
- **Records:** 284,807 transactions (0.173% fraud cases — highly imbalanced)
- **Features:** `Time`, `V1`–`V28` (PCA-transformed features), `Amount`, and target `Class` (`0` = Normal, `1` = Fraud)

## Tech Stack
- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn (`RandomForestClassifier`), Matplotlib, Joblib, Streamlit

## Project Workflow
1. `1_eda.py` — Checks class imbalance, missing values, and top fraud-correlated features (`V17`, `V14`, `V12`).
2. `2_train_and_drift.py` — Uses a chronological 70/30 split, trains a class-weighted Random Forest model, evaluates Precision/Recall/F1/PR-AUC, and monitors 4 sequential future time windows for drift.
3. `3_app.py` — Interactive Streamlit dashboard displaying the Concept Drift report, charts, and a live transaction fraud predictor.

## How to Run
```bash
python -m pip install pandas numpy scikit-learn matplotlib streamlit joblib
python 1_eda.py
python 2_train_and_drift.py
python -m streamlit run 3_app.py