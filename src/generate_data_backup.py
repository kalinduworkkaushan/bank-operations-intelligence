
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

np.random.seed(42)

TOTAL_TRANSACTIONS = 10000
TOTAL_ANOMALIES = 300

# ==========================================
# 2. TRANSACTION CATEGORIES
# ==========================================

channels = [
    "Mobile",
    "Online",
    "ATM",
    "Branch",
    "POS"
]

transaction_types = [
    "Transfer",
    "Withdrawal",
    "Payment",
    "Deposit"
]

merchant_categories = [
    "Groceries",
    "Travel",
    "Shopping",
    "Restaurants",
    "Utilities",
    "Healthcare"
]

countries = [
    "Sri Lanka",
    "India",
    "UK",
    "Singapore",
    "UAE"
]

# ==========================================
# 3. GENERATE SYNTHETIC TRANSACTIONS
# ==========================================

df = pd.DataFrame({

    "transaction_id": [
        f"TXN{i:06d}"
        for i in range(1, TOTAL_TRANSACTIONS + 1)
    ],

    "customer_id": [
        f"CUST{np.random.randint(1, 1501):05d}"
        for _ in range(TOTAL_TRANSACTIONS)
    ],

    "transaction_date": pd.date_range(
        start="2026-01-01",
        periods=TOTAL_TRANSACTIONS,
        freq="h"
    ),

    "channel": np.random.choice(
        channels,
        TOTAL_TRANSACTIONS
    ),

    "transaction_type": np.random.choice(
        transaction_types,
        TOTAL_TRANSACTIONS
    ),

    "merchant_category": np.random.choice(
        merchant_categories,
        TOTAL_TRANSACTIONS
    ),

    "amount": np.round(
        np.random.lognormal(
            mean=5,
            sigma=1,
            size=TOTAL_TRANSACTIONS
        ),
        2
    ),

    "country": np.random.choice(
        countries,
        TOTAL_TRANSACTIONS,
        p=[0.85, 0.04, 0.04, 0.035, 0.035]
    )
})

# ==========================================
# 4. CREATE ADDITIONAL FEATURES
# ==========================================

df["is_international"] = (
    df["country"] != "Sri Lanka"
).astype(int)

df["transaction_hour"] = (
    df["transaction_date"].dt.hour
)

df["transaction_day"] = (
    df["transaction_date"].dt.day_name()
)

# ==========================================
# 5. INJECT SYNTHETIC ANOMALIES
# ==========================================

anomaly_indices = np.random.choice(
    df.index,
    size=TOTAL_ANOMALIES,
    replace=False
)

# Ground-truth label for testing
df["synthetic_anomaly"] = 0

df.loc[
    anomaly_indices,
    "synthetic_anomaly"
] = 1

# Artificially increase transaction amounts
df.loc[
    anomaly_indices,
    "amount"
] *= np.random.uniform(
    5,
    15,
    size=TOTAL_ANOMALIES
)

# ==========================================
# 6. SAVE DATASET
# ==========================================

project_directory = Path(__file__).resolve().parents[1]

output_directory = (
    project_directory / "data" / "raw"
)

output_directory.mkdir(
    parents=True,
    exist_ok=True
)

output_file = (
    output_directory / "transactions.csv"
)

df.to_csv(
    output_file,
    index=False
)

# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n================================")
print("BANK OPERATIONS DATA GENERATOR")
print("================================")

print(f"Total transactions: {len(df)}")

print(
    "Synthetic unusual transactions:",
    df["synthetic_anomaly"].sum()
)

print(
    "Normal transactions:",
    (df["synthetic_anomaly"] == 0).sum()
)

print(
    f"Dataset saved to: {output_file}"
)

print("\nDataset preview:")

print(df.head())

print("\nDataset generation completed!")
