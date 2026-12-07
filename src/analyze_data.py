
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_DIR / "data" / "raw" / "transactions.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLoading transaction dataset...")

df = pd.read_csv(INPUT_FILE)

initial_rows = len(df)

print("Original records:", initial_rows)

# ==========================================
# 3. DATA QUALITY CHECKS
# ==========================================

print("\n========== DATA QUALITY CHECKS ==========")

missing_values = df.isnull().sum()

duplicate_records = df.duplicated().sum()

duplicate_ids = df["transaction_id"].duplicated().sum()

invalid_amounts = (
    pd.to_numeric(df["amount"], errors="coerce").isna().sum()
)

print("\nMissing values:")
print(missing_values)

print("\nDuplicate records:", duplicate_records)
print("Duplicate transaction IDs:", duplicate_ids)
print("Invalid transaction amounts:", invalid_amounts)

# ==========================================
# 4. DATA CLEANING
# ==========================================

print("\nCleaning dataset...")

df["transaction_date"] = pd.to_datetime(
    df["transaction_date"],
    errors="coerce"
)

df["amount"] = pd.to_numeric(
    df["amount"],
    errors="coerce"
)

# Remove duplicate transaction IDs
df = df.drop_duplicates(
    subset=["transaction_id"]
)

# Remove rows with invalid critical values
df = df.dropna(
    subset=[
        "transaction_id",
        "customer_id",
        "transaction_date",
        "amount"
    ]
)

# Remove non-positive transaction amounts
df = df[df["amount"] > 0].copy()

# Ensure anomaly labels are integers
df["synthetic_anomaly"] = (
    df["synthetic_anomaly"].fillna(0).astype(int)
)

# ==========================================
# 5. CREATE ANALYTICAL FEATURES
# ==========================================

df["transaction_month"] = (
    df["transaction_date"].dt.month_name()
)

df["transaction_year"] = (
    df["transaction_date"].dt.year
)

df["transaction_day"] = (
    df["transaction_date"].dt.day_name()
)

# ==========================================
# 6. GENERAL STATISTICS
# ==========================================

total_transactions = len(df)

total_customers = df["customer_id"].nunique()

total_transaction_value = df["amount"].sum()

average_transaction = df["amount"].mean()

median_transaction = df["amount"].median()

normal_count = (
    df["synthetic_anomaly"] == 0
).sum()

unusual_count = (
    df["synthetic_anomaly"] == 1
).sum()

unusual_percentage = (
    unusual_count / total_transactions * 100
    if total_transactions else 0
)

# ==========================================
# 7. TRANSACTION ANALYSIS
# ==========================================

transactions_by_channel = (
    df.groupby("channel")["amount"]
    .agg(["count", "sum", "mean"])
    .sort_values("count", ascending=False)
)

transactions_by_country = (
    df.groupby("country")["amount"]
    .agg(["count", "sum", "mean"])
    .sort_values("count", ascending=False)
)

transactions_by_type = (
    df.groupby("transaction_type")["amount"]
    .agg(["count", "sum", "mean"])
    .sort_values("count", ascending=False)
)

# Compare normal and artificially unusual records
anomaly_comparison = (
    df.groupby("synthetic_anomaly")["amount"]
    .agg(["count", "mean", "median", "max"])
)

# ==========================================
# 8. SAVE CLEANED DATA
# ==========================================

cleaned_file = (
    OUTPUT_DIR / "cleaned_transactions.csv"
)

df.to_csv(cleaned_file, index=False)

# ==========================================
# 9. GENERATE CHARTS
# ==========================================

# Chart 1: Transaction distribution by channel

plt.figure(figsize=(9, 5))

df["channel"].value_counts().plot(
    kind="bar",
    title="Transactions by Channel"
)

plt.xlabel("Transaction Channel")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(REPORT_DIR / "transactions_by_channel.png")
plt.close()

# Chart 2: Transaction amount distribution

plt.figure(figsize=(9, 5))

plt.hist(
    df["amount"],
    bins=50,
    edgecolor="black"
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(REPORT_DIR / "transaction_amount_distribution.png")
plt.close()

# Chart 3: Normal vs injected unusual transactions

plt.figure(figsize=(7, 5))

df["synthetic_anomaly"].value_counts().sort_index().plot(
    kind="bar"
)

plt.title("Normal vs Injected Unusual Transactions")
plt.xlabel("Synthetic Anomaly Label (0 = Normal, 1 = Unusual)")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(REPORT_DIR / "anomaly_distribution.png")
plt.close()

# ==========================================
# 10. GENERATE SUMMARY REPORT
# ==========================================

report = f"""
BANK OPERATIONS INTELLIGENCE
DATA QUALITY AND ANALYSIS REPORT
========================================

DATASET OVERVIEW

Original records: {initial_rows}
Cleaned records: {total_transactions}
Removed records: {initial_rows - total_transactions}
Unique customers: {total_customers}

DATA QUALITY

Missing values before cleaning: {missing_values.sum()}
Duplicate records before cleaning: {duplicate_records}
Duplicate transaction IDs before cleaning: {duplicate_ids}
Invalid amounts before cleaning: {invalid_amounts}

TRANSACTION STATISTICS

Total transaction value: {total_transaction_value:,.2f}
Average transaction amount: {average_transaction:,.2f}
Median transaction amount: {median_transaction:,.2f}

SYNTHETIC ANOMALY LABELS

Normal transactions: {normal_count}
Injected unusual transactions: {unusual_count}
Injected unusual percentage: {unusual_percentage:.2f}%

NOTE:
These labels are artificially generated for project testing.
They do not represent verified financial fraud.

TRANSACTIONS BY CHANNEL

{transactions_by_channel.to_string()}

TRANSACTIONS BY COUNTRY

{transactions_by_country.to_string()}

TRANSACTIONS BY TYPE

{transactions_by_type.to_string()}

NORMAL VS UNUSUAL AMOUNTS

{anomaly_comparison.to_string()}
"""

report_file = REPORT_DIR / "analysis_report.txt"

report_file.write_text(report, encoding="utf-8")

# ==========================================
# 11. DISPLAY RESULTS
# ==========================================

print("\n========== ANALYSIS RESULTS ==========")

print("Total cleaned transactions:", total_transactions)
print("Unique customers:", total_customers)

print(f"Total transaction value: {total_transaction_value:,.2f}")
print(f"Average transaction: {average_transaction:,.2f}")

print("\nTransactions by channel:")
print(transactions_by_channel)

print("\nNormal vs unusual transaction comparison:")
print(anomaly_comparison)

print("\nFiles generated successfully!")

print("Cleaned dataset:", cleaned_file)
print("Analysis report:", report_file)
print("Charts directory:", REPORT_DIR)

print("\nPHASE 2 COMPLETED!")
