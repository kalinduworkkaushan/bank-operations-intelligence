
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_DIR / "data" / "raw" / "transactions_v3.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================
# 2. LOAD DATA
# =====================================================

print("\nLoading revised transaction dataset...")

df = pd.read_csv(INPUT_FILE)
initial_rows = len(df)

print("Original records:", initial_rows)

# =====================================================
# 3. DATA QUALITY CHECKS
# =====================================================

missing_values = df.isnull().sum()
duplicate_records = df.duplicated().sum()
duplicate_ids = df["transaction_id"].duplicated().sum()

invalid_amounts = (
    pd.to_numeric(df["amount"], errors="coerce").isna().sum()
)

print("\n========== DATA QUALITY ==========")
print("Missing values:", missing_values.sum())
print("Duplicate records:", duplicate_records)
print("Duplicate transaction IDs:", duplicate_ids)
print("Invalid amounts:", invalid_amounts)

# =====================================================
# 4. DATA CLEANING
# =====================================================

df["transaction_date"] = pd.to_datetime(
    df["transaction_date"], errors="coerce"
)

df["amount"] = pd.to_numeric(
    df["amount"], errors="coerce"
)

df = df.drop_duplicates(
    subset=["transaction_id"]
)

df = df.dropna(subset=[
    "transaction_id",
    "customer_id",
    "transaction_date",
    "amount",
    "synthetic_anomaly",
    "anomaly_type"
])

df = df[df["amount"] > 0].copy()

df["synthetic_anomaly"] = (
    df["synthetic_anomaly"].astype(int)
)

# Validate consistency between labels and anomaly types.
expected_labels = (
    df["anomaly_type"] != "Normal"
).astype(int)

if not df["synthetic_anomaly"].equals(expected_labels):
    raise ValueError("Anomaly labels do not match anomaly types.")

# =====================================================
# 5. FEATURE ENGINEERING
# =====================================================

df["transaction_month"] = (
    df["transaction_date"].dt.month_name()
)

df["transaction_year"] = (
    df["transaction_date"].dt.year
)

df["transaction_day"] = (
    df["transaction_date"].dt.day_name()
)

df["transaction_hour"] = (
    df["transaction_date"].dt.hour
)

# =====================================================
# 6. GENERAL STATISTICS
# =====================================================

total_transactions = len(df)
total_customers = df["customer_id"].nunique()

total_transaction_value = df["amount"].sum()
average_transaction = df["amount"].mean()
median_transaction = df["amount"].median()

normal_count = (df["synthetic_anomaly"] == 0).sum()
anomaly_count = (df["synthetic_anomaly"] == 1).sum()

anomaly_percentage = (
    anomaly_count / total_transactions * 100
)

# =====================================================
# 7. ANALYTICAL SUMMARIES
# =====================================================

transactions_by_channel = (
    df.groupby("channel")["amount"]
    .agg(["count", "sum", "mean", "median"])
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

anomaly_analysis = (
    df.groupby("anomaly_type")
    .agg(
        transactions=("transaction_id", "count"),
        average_amount=("amount", "mean"),
        median_amount=("amount", "median"),
        maximum_amount=("amount", "max")
    )
)

monthly_analysis = (
    df.groupby(df["transaction_date"].dt.to_period("M"))
    .agg(
        transactions=("transaction_id", "count"),
        total_value=("amount", "sum")
    )
)

hourly_analysis = (
    df.groupby("transaction_hour")
    .size()
    .rename("transactions")
)

customer_activity = (
    df.groupby("customer_id")
    .size()
    .describe()
)

# =====================================================
# 8. SAVE CLEANED DATA
# =====================================================

cleaned_file = (
    OUTPUT_DIR / "cleaned_transactions_v3.csv"
)

df.to_csv(cleaned_file, index=False)

# =====================================================
# 9. SAVE ANALYTICAL TABLES
# =====================================================

anomaly_analysis.to_csv(
    REPORT_DIR / "anomaly_analysis_v3.csv"
)

monthly_analysis.to_csv(
    REPORT_DIR / "monthly_trends_v3.csv"
)

transactions_by_channel.to_csv(
    REPORT_DIR / "channel_analysis_v3.csv"
)

hourly_analysis.to_csv(
    REPORT_DIR / "hourly_activity_v3.csv"
)

# =====================================================
# 10. VISUALIZATIONS
# =====================================================

# Chart 1: Transaction channels

plt.figure(figsize=(9, 5))

df["channel"].value_counts().plot(kind="bar")

plt.title("Transactions by Channel")
plt.xlabel("Channel")
plt.ylabel("Transactions")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(REPORT_DIR / "channels_v3.png", dpi=150)
plt.close()

# Chart 2: Transaction amounts

plt.figure(figsize=(9, 5))

plt.hist(
    df["amount"],
    bins=50,
    edgecolor="black"
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Amount")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(REPORT_DIR / "amount_distribution_v3.png", dpi=150)
plt.close()

# Chart 3: Log-transformed transaction amounts

plt.figure(figsize=(9, 5))

plt.hist(
    np.log1p(df["amount"]),
    bins=50,
    edgecolor="black"
)

plt.title("Log-Transformed Transaction Amounts")
plt.xlabel("log(1 + Amount)")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(REPORT_DIR / "amount_log_distribution_v3.png", dpi=150)
plt.close()

# Chart 4: Anomaly categories

plt.figure(figsize=(10, 5))

df["anomaly_type"].value_counts().plot(kind="bar")

plt.title("Synthetic Anomaly Categories")
plt.xlabel("Category")
plt.ylabel("Transactions")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(REPORT_DIR / "anomaly_categories_v3.png", dpi=150)
plt.close()

# Chart 5: Monthly transaction activity

plt.figure(figsize=(10, 5))

monthly_analysis["transactions"].plot(kind="line", marker="o")

plt.title("Monthly Transaction Activity")
plt.xlabel("Month")
plt.ylabel("Transactions")
plt.tight_layout()

plt.savefig(REPORT_DIR / "monthly_activity_v3.png", dpi=150)
plt.close()

# Chart 6: Hourly activity

plt.figure(figsize=(10, 5))

hourly_analysis.plot(kind="bar")

plt.title("Transaction Activity by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Transactions")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(REPORT_DIR / "hourly_activity_chart_v3.png", dpi=150)
plt.close()

# =====================================================
# 11. GENERATE REPORT
# =====================================================

report = f"""
BANK OPERATIONS INTELLIGENCE
REVISED DATA QUALITY AND EDA REPORT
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
Synthetic anomalies: {anomaly_count}
Synthetic anomaly percentage: {anomaly_percentage:.2f}%

ANOMALY BREAKDOWN

{anomaly_analysis.to_string()}

TRANSACTIONS BY CHANNEL

{transactions_by_channel.to_string()}

TRANSACTIONS BY COUNTRY

{transactions_by_country.to_string()}

TRANSACTIONS BY TYPE

{transactions_by_type.to_string()}

MONTHLY ANALYSIS

{monthly_analysis.to_string()}

HOURLY ANALYSIS

{hourly_analysis.to_string()}

CUSTOMER ACTIVITY

{customer_activity.to_string()}

IMPORTANT LIMITATION

The dataset is synthetic.
Anomaly labels are artificially injected scenarios.
They are not verified financial fraud labels.
Model performance on this dataset cannot establish
real-world banking fraud detection performance.
"""

report_file = REPORT_DIR / "analysis_report_v3.txt"

report_file.write_text(report, encoding="utf-8")

# =====================================================
# 12. DISPLAY RESULTS
# =====================================================

print("\n========== REVISED ANALYSIS RESULTS ==========")

print("Cleaned transactions:", total_transactions)
print("Unique customers:", total_customers)

print(f"Total transaction value: {total_transaction_value:,.2f}")
print(f"Average transaction: {average_transaction:,.2f}")

print("\nAnomaly breakdown:")
print(anomaly_analysis)

print("\nMonthly analysis:")
print(monthly_analysis)

print("\nFiles generated:")
print("Cleaned dataset:", cleaned_file)
print("Analysis report:", report_file)

print("\nPHASE 2 REVISED COMPLETED!")

