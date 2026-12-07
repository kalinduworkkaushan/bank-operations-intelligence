
import pandas as pd
import numpy as np
from pathlib import Path

# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "cleaned_transactions_v3.csv"
)

EXPECTED_TRANSACTIONS = 10_000
EXPECTED_ANOMALIES = 300
EXPECTED_PER_CATEGORY = 75

EXPECTED_CATEGORIES = [
    "Normal",
    "High_Value",
    "Unusual_International",
    "Rapid_Repeat",
    "Unusual_Hour"
]

# =====================================================
# 2. LOAD DATA
# =====================================================

print("\n==============================================")
print("BANK OPERATIONS INTELLIGENCE")
print("V3 DATA VALIDATION")
print("==============================================")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

df["transaction_date"] = pd.to_datetime(
    df["transaction_date"],
    errors="coerce"
)

print(f"\nDataset loaded: {INPUT_FILE}")
print(f"Total records: {len(df):,}")

# =====================================================
# 3. STRUCTURAL VALIDATION
# =====================================================

print("\n========== STRUCTURAL VALIDATION ==========")

required_columns = [
    "transaction_id",
    "customer_id",
    "transaction_date",
    "channel",
    "transaction_type",
    "merchant_category",
    "amount",
    "country",
    "synthetic_anomaly",
    "anomaly_type",
    "is_international",
    "transaction_hour",
    "transaction_day"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

print("Missing columns:", missing_columns)

print("Missing values:", df.isnull().sum().sum())

print("Duplicate records:", df.duplicated().sum())

print(
    "Duplicate transaction IDs:",
    df["transaction_id"].duplicated().sum()
)

print("Invalid transaction amounts:", (df["amount"] <= 0).sum())

print(
    "Invalid transaction timestamps:",
    df["transaction_date"].isna().sum()
)

# =====================================================
# 4. DATASET SIZE VALIDATION
# =====================================================

print("\n========== DATASET SIZE ==========")

print("Expected transactions:", EXPECTED_TRANSACTIONS)
print("Actual transactions:", len(df))

print("Expected anomalies:", EXPECTED_ANOMALIES)

print(
    "Actual anomalies:",
    df["synthetic_anomaly"].sum()
)

print(
    "Unique customers:",
    df["customer_id"].nunique()
)

# =====================================================
# 5. ANOMALY LABEL VALIDATION
# =====================================================

print("\n========== ANOMALY LABEL VALIDATION ==========")

category_counts = df["anomaly_type"].value_counts()

print("\nAnomaly category counts:")
print(category_counts)

for category in EXPECTED_CATEGORIES:

    actual_count = category_counts.get(category, 0)

    print(
        f"{category}: "
        f"{actual_count} "
        f"(Expected: "
        f"{EXPECTED_TRANSACTIONS - EXPECTED_ANOMALIES if category == 'Normal' else EXPECTED_PER_CATEGORY})"
    )

label_mismatches = (
    df["synthetic_anomaly"]
    != (df["anomaly_type"] != "Normal").astype(int)
).sum()

print("\nAnomaly label mismatches:", label_mismatches)

# =====================================================
# 6. INTERNATIONAL TRANSACTION VALIDATION
# =====================================================

print("\n========== INTERNATIONAL TRANSACTION VALIDATION ==========")

international_by_category = (
    df.groupby("anomaly_type")
    .agg(
        transactions=("transaction_id", "count"),
        international_transactions=("is_international", "sum")
    )
)

international_by_category["international_rate_pct"] = (
    international_by_category["international_transactions"]
    / international_by_category["transactions"]
    * 100
)

print(international_by_category)

normal_international_rate = (
    df.loc[
        df["anomaly_type"] == "Normal",
        "is_international"
    ].mean() * 100
)

unusual_international_rate = (
    df.loc[
        df["anomaly_type"] == "Unusual_International",
        "is_international"
    ].mean() * 100
)

print(
    f"\nNormal international rate: "
    f"{normal_international_rate:.2f}%"
)

print(
    f"Unusual international rate: "
    f"{unusual_international_rate:.2f}%"
)

# =====================================================
# 7. HIGH-VALUE ANOMALY VALIDATION
# =====================================================

print("\n========== HIGH-VALUE VALIDATION ==========")

amount_summary = (
    df.groupby("anomaly_type")["amount"]
    .agg([
        "count",
        "mean",
        "median",
        "min",
        "max"
    ])
)

print(amount_summary)

normal_median = df.loc[
    df["anomaly_type"] == "Normal",
    "amount"
].median()

high_value_median = df.loc[
    df["anomaly_type"] == "High_Value",
    "amount"
].median()

if normal_median > 0:

    median_ratio = high_value_median / normal_median

    print(
        f"\nHigh-value median / Normal median: "
        f"{median_ratio:.2f}x"
    )

# =====================================================
# 8. RAPID-REPEAT VALIDATION
# =====================================================

print("\n========== RAPID-REPEAT VALIDATION ==========")

rapid_df = df[
    df["anomaly_type"] == "Rapid_Repeat"
].copy()

rapid_customer_counts = (
    rapid_df.groupby("customer_id")
    .size()
)

print(
    "Customers with rapid-repeat anomalies:",
    len(rapid_customer_counts)
)

print("\nRapid-repeat transactions per customer:")
print(rapid_customer_counts.value_counts().sort_index())

gap_results = []

for customer_id, group in rapid_df.groupby("customer_id"):

    group = group.sort_values("transaction_date")

    gaps = (
        group["transaction_date"]
        .diff()
        .dt.total_seconds()
        .dropna()
    )

    gap_results.extend(gaps.tolist())

if gap_results:

    print(
        "\nMinimum interval (seconds):",
        min(gap_results)
    )

    print(
        "Maximum interval (seconds):",
        max(gap_results)
    )

    print(
        "Intervals within 30-180 seconds:",
        sum(
            30 <= gap <= 180
            for gap in gap_results
        ),
        "/",
        len(gap_results)
    )

# =====================================================
# 9. UNUSUAL-HOUR VALIDATION
# =====================================================

print("\n========== UNUSUAL-HOUR VALIDATION ==========")

hour_summary = (
    df.groupby("anomaly_type")["transaction_hour"]
    .agg(["count", "mean", "min", "max"])
)

print(hour_summary)

print(
    "\nNote: Customer preferred-hour profiles are not "
    "stored in the transaction dataset."
)

print(
    "Therefore, this script cannot independently verify "
    "whether each unusual-hour transaction differs from "
    "that customer's actual normal behaviour."
)

# =====================================================
# 10. TIMESTAMP AND DISTRIBUTION VALIDATION
# =====================================================

print("\n========== TIMESTAMP VALIDATION ==========")

print("Earliest transaction:", df["transaction_date"].min())

print("Latest transaction:", df["transaction_date"].max())

print(
    "\nTransactions by month:"
)

print(
    df["transaction_date"]
    .dt.month
    .value_counts()
    .sort_index()
)

print(
    "\nTransactions by hour:"
)

print(
    df["transaction_hour"]
    .value_counts()
    .sort_index()
)

# =====================================================
# 11. AUTOMATED VALIDATION SUMMARY
# =====================================================

print("\n========== AUTOMATED VALIDATION SUMMARY ==========")

checks = {
    "Expected transaction count": (
        len(df) == EXPECTED_TRANSACTIONS
    ),

    "Expected anomaly count": (
        df["synthetic_anomaly"].sum() == EXPECTED_ANOMALIES
    ),

    "No missing values": (
        df.isnull().sum().sum() == 0
    ),

    "No duplicate records": (
        df.duplicated().sum() == 0
    ),

    "Unique transaction IDs": (
        df["transaction_id"].is_unique
    ),

    "Positive transaction amounts": (
        (df["amount"] > 0).all()
    ),

    "Valid timestamps": (
        df["transaction_date"].notna().all()
    ),

    "Correct anomaly labels": (
        label_mismatches == 0
    ),

    "All expected anomaly categories": (
        set(category_counts.index) == set(EXPECTED_CATEGORIES)
    ),

    "Correct category counts": (
        category_counts.get("Normal", 0) == 9700
        and all(
            category_counts.get(category, 0) == EXPECTED_PER_CATEGORY
            for category in EXPECTED_CATEGORIES
            if category != "Normal"
        )
    )
}

passed = 0

for check_name, result in checks.items():

    status = "PASS" if result else "FAIL"

    print(f"[{status}] {check_name}")

    if result:
        passed += 1

print("\n==============================================")

print(
    f"Validation checks passed: "
    f"{passed}/{len(checks)}"
)

if passed == len(checks):

    print("STRUCTURAL VALIDATION PASSED")

else:

    print("STRUCTURAL VALIDATION FAILED")

print("==============================================")

print(
    "\nIMPORTANT: Passing these checks does not establish "
    "that synthetic anomaly labels represent real banking fraud."
)
