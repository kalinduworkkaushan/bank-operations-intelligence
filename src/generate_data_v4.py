
import pandas as pd
import numpy as np
from pathlib import Path

# =====================================================
# 1. CONFIGURATION
# =====================================================

SEED = 42
TOTAL_TRANSACTIONS = 10_000
TOTAL_CUSTOMERS = 1_500
TOTAL_ANOMALIES = 300

rng = np.random.default_rng(SEED)

# =====================================================
# 2. TRANSACTION CATEGORIES
# =====================================================

channels = ["Mobile", "Online", "ATM", "Branch", "POS"]

channel_probabilities = [0.30, 0.25, 0.12, 0.08, 0.25]

transaction_types = [
    "Transfer", "Withdrawal", "Payment", "Deposit"
]

transaction_type_probabilities = [
    0.35, 0.20, 0.30, 0.15
]

merchant_categories = [
    "Groceries",
    "Travel",
    "Shopping",
    "Restaurants",
    "Utilities",
    "Healthcare"
]

# =====================================================
# 3. CUSTOMER PROFILES
# =====================================================

customer_ids = [
    f"CUST{i:05d}"
    for i in range(1, TOTAL_CUSTOMERS + 1)
]

# Unequal customer activity.
customer_weights = rng.lognormal(
    mean=0,
    sigma=0.8,
    size=TOTAL_CUSTOMERS
)

customer_weights /= customer_weights.sum()

selected_customers = rng.choice(
    customer_ids,
    size=TOTAL_TRANSACTIONS,
    p=customer_weights
)

# Individual customer behavioural profiles.
customer_profile = pd.DataFrame({
    "customer_id": customer_ids,

    # Typical transaction spending.
    "spending_multiplier": rng.lognormal(
        mean=0,
        sigma=0.45,
        size=TOTAL_CUSTOMERS
    ),

    # Preferred transaction channel.
    "preferred_channel": rng.choice(
        channels,
        size=TOTAL_CUSTOMERS
    ),

    # Customer's usual international activity.
    "international_probability": rng.beta(
        a=1.5,
        b=12,
        size=TOTAL_CUSTOMERS
    ),

    # Customer's familiar foreign transaction country.
    "preferred_foreign_country": rng.choice(
        ["India", "UK", "Singapore", "UAE"],
        size=TOTAL_CUSTOMERS
    ),

    # Customer's typical transaction hour.
    "preferred_hour": rng.choice(
        np.arange(7, 22),
        size=TOTAL_CUSTOMERS
    )
})

profile_lookup = customer_profile.set_index("customer_id")

spending_multipliers = np.array([
    profile_lookup.loc[c, "spending_multiplier"]
    for c in selected_customers
])

preferred_channels = np.array([
    profile_lookup.loc[c, "preferred_channel"]
    for c in selected_customers
])

international_probabilities = np.array([
    profile_lookup.loc[c, "international_probability"]
    for c in selected_customers
])

preferred_foreign_countries = np.array([
    profile_lookup.loc[c, "preferred_foreign_country"]
    for c in selected_customers
])

preferred_hours = np.array([
    profile_lookup.loc[c, "preferred_hour"]
    for c in selected_customers
])

# Customers are more likely to use their preferred channel.
random_channels = rng.choice(
    channels,
    size=TOTAL_TRANSACTIONS,
    p=channel_probabilities
)

selected_channels = np.where(
    rng.random(TOTAL_TRANSACTIONS) < 0.55,
    preferred_channels,
    random_channels
)

# =====================================================
# 4. REALISTICALLY DISTRIBUTED TIMESTAMPS
# =====================================================

# Synthetic historical observation period:
# 1 January 2025 - 31 December 2025.

start_date = pd.Timestamp("2025-01-01")

# Different activity levels by day of the week.
weekday_weights = np.array([
    1.15, 1.15, 1.15, 1.15, 1.20, 0.90, 0.75
])

# Different activity levels by hour.
hour_weights = np.array([
    0.15, 0.08, 0.05, 0.04, 0.04, 0.08,
    0.25, 0.55, 0.85, 1.00, 1.05, 1.10,
    1.15, 1.05, 1.00, 1.05, 1.15, 1.30,
    1.35, 1.25, 1.00, 0.75, 0.45, 0.25
])

# Generate dates with varying weekday activity.
day_numbers = np.arange(365)

day_probabilities = np.array([
    weekday_weights[
        (start_date + pd.Timedelta(days=int(day))).day_of_week
    ]
    for day in day_numbers
])

day_probabilities /= day_probabilities.sum()

selected_days = rng.choice(
    day_numbers,
    size=TOTAL_TRANSACTIONS,
    p=day_probabilities
)

# Generate normal transaction hours using customer preferences.
# 70% occur within three hours of the customer's preferred hour.
# 30% follow the overall banking activity distribution.

use_preferred_hour = (
    rng.random(TOTAL_TRANSACTIONS) < 0.70
)

hour_offsets = rng.integers(
    -3, 4,
    size=TOTAL_TRANSACTIONS
)

customer_hours = (
    preferred_hours + hour_offsets
) % 24

global_hours = rng.choice(
    np.arange(24),
    size=TOTAL_TRANSACTIONS,
    p=hour_weights / hour_weights.sum()
)

selected_hours = np.where(
    use_preferred_hour,
    customer_hours,
    global_hours
)

selected_minutes = rng.integers(
    0, 60,
    size=TOTAL_TRANSACTIONS
)

selected_seconds = rng.integers(
    0, 60,
    size=TOTAL_TRANSACTIONS
)

transaction_dates = (
    start_date
    + pd.to_timedelta(selected_days, unit="D")
    + pd.to_timedelta(selected_hours, unit="h")
    + pd.to_timedelta(selected_minutes, unit="m")
    + pd.to_timedelta(selected_seconds, unit="s")
)

# =====================================================
# 5. GENERATE NORMAL TRANSACTIONS
# =====================================================

amounts = (
    rng.lognormal(
        mean=5,
        sigma=1,
        size=TOTAL_TRANSACTIONS
    )
    * spending_multipliers
)

amounts = np.round(amounts, 2)

# Generate countries based on individual customer behaviour.
# Customers can make legitimate international transactions.

transaction_countries = np.where(
    rng.random(TOTAL_TRANSACTIONS) < international_probabilities,
    preferred_foreign_countries,
    "Sri Lanka"
)

df = pd.DataFrame({
    "transaction_id": [
        f"TXN{i:06d}"
        for i in range(1, TOTAL_TRANSACTIONS + 1)
    ],

    "customer_id": selected_customers,

    "transaction_date": transaction_dates,

    "channel": selected_channels,

    "transaction_type": rng.choice(
        transaction_types,
        size=TOTAL_TRANSACTIONS,
        p=transaction_type_probabilities
    ),

    "merchant_category": rng.choice(
        merchant_categories,
        size=TOTAL_TRANSACTIONS
    ),

    "amount": amounts,

    "country": transaction_countries
})

# =====================================================
# 6. INJECT FOUR SYNTHETIC ANOMALY SCENARIOS
# =====================================================

df["synthetic_anomaly"] = 0
df["anomaly_type"] = "Normal"

available_indices = rng.permutation(df.index)

scenario_size = TOTAL_ANOMALIES // 4

high_value_indices = available_indices[
    :scenario_size
]

international_indices = available_indices[
    scenario_size:scenario_size * 2
]

rapid_repeat_indices = available_indices[
    scenario_size * 2:scenario_size * 3
]

unusual_hour_indices = available_indices[
    scenario_size * 3:scenario_size * 4
]

# -----------------------------------------------------
# Scenario 1: Unusually high customer-relative values
# -----------------------------------------------------

high_value_customers = df.loc[
    high_value_indices, "customer_id"
].to_numpy()

customer_spending = np.array([
    profile_lookup.loc[c, "spending_multiplier"]
    for c in high_value_customers
])

high_value_baseline = (
    rng.lognormal(
        mean=5,
        sigma=1,
        size=scenario_size
    )
    * customer_spending
)

df.loc[
    high_value_indices, "amount"
] = np.round(
    high_value_baseline * rng.uniform(
        8, 12,
        size=scenario_size
    ),
    2
)

df.loc[
    high_value_indices, "anomaly_type"
] = "High_Value"

# -----------------------------------------------------
# Scenario 2: Unusual international transactions
# -----------------------------------------------------

# Select a foreign country that differs from the customer's
# familiar foreign transaction country.

unusual_countries = []

for customer_id in df.loc[
    international_indices, "customer_id"
]:

    familiar_country = profile_lookup.loc[
        customer_id, "preferred_foreign_country"
    ]

    alternatives = [
        country
        for country in ["India", "UK", "Singapore", "UAE"]
        if country != familiar_country
    ]

    unusual_countries.append(
        rng.choice(alternatives)
    )

df.loc[
    international_indices, "country"
] = unusual_countries

df.loc[
    international_indices, "anomaly_type"
] = "Unusual_International"

# -----------------------------------------------------
# Scenario 3: Rapid repeated transactions
# -----------------------------------------------------

# Fifteen customers receive five transactions each
# within a short, randomly varying time window.

burst_customers = rng.choice(
    customer_ids,
    size=15,
    replace=False
)

burst_start = pd.Timestamp(
    "2025-06-15 10:00:00"
)

for customer_number, customer_id in enumerate(burst_customers):

    indices = rapid_repeat_indices[
        customer_number * 5:
        (customer_number + 1) * 5
    ]

    burst_time = (
        burst_start
        + pd.Timedelta(days=customer_number)
        + pd.Timedelta(
            minutes=int(rng.integers(0, 60))
        )
    )

    # Random intervals between 30 seconds and 3 minutes.
    intervals = rng.integers(
        30, 181,
        size=4
    )

    elapsed_seconds = np.concatenate([
        [0],
        np.cumsum(intervals)
    ])

    burst_timestamps = [
        burst_time + pd.Timedelta(
            seconds=int(seconds)
        )
        for seconds in elapsed_seconds
    ]

    df.loc[
        indices, "customer_id"
    ] = customer_id

    df.loc[
        indices, "transaction_date"
    ] = burst_timestamps

df.loc[
    rapid_repeat_indices, "anomaly_type"
] = "Rapid_Repeat"

# -----------------------------------------------------
# Scenario 4: Unusual customer-relative transaction hours
# -----------------------------------------------------

unusual_hour_customers = df.loc[
    unusual_hour_indices, "customer_id"
].to_numpy()

customer_usual_hours = np.array([
    profile_lookup.loc[c, "preferred_hour"]
    for c in unusual_hour_customers
])

unusual_hours = []

for usual_hour in customer_usual_hours:

    candidate_hours = [
        hour
        for hour in range(24)
        if min(
            abs(hour - usual_hour),
            24 - abs(hour - usual_hour)
        ) >= 8
    ]

    unusual_hours.append(
        rng.choice(candidate_hours)
    )

original_dates = df.loc[
    unusual_hour_indices, "transaction_date"
]

df.loc[
    unusual_hour_indices, "transaction_date"
] = (
    original_dates.dt.normalize()
    + pd.to_timedelta(unusual_hours, unit="h")
    + pd.to_timedelta(
        rng.integers(0, 60, size=scenario_size),
        unit="m"
    )
    + pd.to_timedelta(
        rng.integers(0, 60, size=scenario_size),
        unit="s"
    )
)

df.loc[
    unusual_hour_indices, "anomaly_type"
] = "Unusual_Hour"

# =====================================================
# 7. DERIVE ADDITIONAL FEATURES
# =====================================================

df["synthetic_anomaly"] = (
    df["anomaly_type"] != "Normal"
).astype(int)

df["is_international"] = (
    df["country"] != "Sri Lanka"
).astype(int)

df["transaction_hour"] = (
    df["transaction_date"].dt.hour
)

df["transaction_day"] = (
    df["transaction_date"].dt.day_name()
)

# Sort chronologically for easier analysis.
df = df.sort_values(
    "transaction_date"
).reset_index(drop=True)

# =====================================================
# 8. SAVE NEW DATASET SEPARATELY
# =====================================================

project_directory = Path(__file__).resolve().parents[1]

output_directory = (
    project_directory / "data" / "raw"
)

output_directory.mkdir(
    parents=True,
    exist_ok=True
)

# IMPORTANT: Save as V3. Do not overwrite V2.
output_file = (
    output_directory / "transactions_v3.csv"
)

df.to_csv(
    output_file,
    index=False
)

# =====================================================
# 9. DISPLAY RESULTS
# =====================================================

print("\n========================================")
print("BANK OPERATIONS INTELLIGENCE")
print("V3 SYNTHETIC DATA GENERATOR")
print("========================================")

print(f"Total transactions: {len(df):,}")

print(
    f"Unique customers: {df['customer_id'].nunique():,}"
)

print(
    f"Anomalies: {df['synthetic_anomaly'].sum():,}"
)

print(
    f"Normal transactions: "
    f"{(df['synthetic_anomaly'] == 0).sum():,}"
)

print(
    f"Date range: {df['transaction_date'].min()} "
    f"to {df['transaction_date'].max()}"
)

print("\nAnomaly breakdown:")

print(
    df["anomaly_type"].value_counts()
)

print("\nChannel distribution:")

print(
    df["channel"].value_counts()
)

print("\nInternational transaction distribution:")

print(
    df["is_international"].value_counts()
)

print("\nHourly transaction distribution:")

print(
    df["transaction_hour"].value_counts().sort_index()
)

print("\nDataset preview:")

print(df.head())

print(f"\nNew dataset saved to: {output_file}")

print("\nV3 dataset generation completed!")
