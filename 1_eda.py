import os
import matplotlib.pyplot as plt
import pandas as pd

os.makedirs("plots", exist_ok=True)

# 1. Real Kaggle dataset load karein
df = pd.read_csv("data/creditcard.csv")

print("=== DATASET OVERVIEW ===")
print(f"Total Rows: {df.shape[0]:,} | Total Columns: {df.shape[1]}")
print(f"Missing Values: {df.isnull().sum().sum()}")

# 2. Class Imbalance check (0 = Normal, 1 = Fraud)
counts = df["Class"].value_counts()
fraud_pct = (counts[1] / len(df)) * 100
print(f"\nNormal Transactions (0): {counts[0]:,}")
print(f"Fraud Transactions  (1): {counts[1]:,} ({fraud_pct:.3f}%)")

# 3. Top features jo Fraud (Class) se sab se zyada correlated hain
correlations = df.corr()["Class"].drop("Class").abs().sort_values(ascending=False)
print("\nTop 5 Fraud-Correlated Features:")
print(correlations.head(5))

# 4. Class distribution chart save karein
plt.figure(figsize=(6, 4))
counts.plot(kind="bar", color=["#2ecc71", "#e74c3c"])
plt.title("Transaction Class Distribution (0 = Normal, 1 = Fraud)")
plt.xlabel("Class")
plt.ylabel("Count (Log Scale)")
plt.yscale("log")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("plots/class_distribution.png")
print("\nChart saved: plots/class_distribution.png")