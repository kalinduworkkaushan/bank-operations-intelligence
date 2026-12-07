
import os
import pandas as pd

from pathlib import Path
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "cleaned_transactions_v3.csv"
)

TABLE_NAME = "transactions_v3"

DB_USER = "postgres"
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = "localhost"
DB_PORT = 5432
DB_NAME = "bank_operations"

EXPECTED_ROWS = 10000


# =====================================================
# 2. DATABASE CONNECTION
# =====================================================

def create_database_engine():

    if not DB_PASSWORD:
        raise ValueError(
            "DB_PASSWORD environment variable is missing."
        )

    connection_url = URL.create(
        drivername="postgresql+psycopg",
        username=DB_USER,
        password=DB_PASSWORD,
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME
    )

    return create_engine(connection_url)


# =====================================================
# 3. DATA VALIDATION
# =====================================================

def validate_dataset(df):

    print("\n========== DATASET VALIDATION ==========")

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows, found {len(df)}."
        )

    if df["transaction_id"].duplicated().any():
        raise ValueError("Duplicate transaction IDs detected.")

    if df.isnull().sum().sum() > 0:
        raise ValueError("Missing values detected.")

    if df["synthetic_anomaly"].sum() != 300:
        raise ValueError("Unexpected synthetic anomaly count.")

    print("Record count: PASS")
    print("Duplicate IDs: PASS")
    print("Missing values: PASS")
    print("Anomaly count: PASS")


# =====================================================
# 4. LOAD DATA INTO POSTGRESQL
# =====================================================

def main():

    print("\nBANK OPERATIONS INTELLIGENCE")
    print("PHASE 3 - POSTGRESQL DATA LOADING")
    print("=" * 55)

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    print("\nLoading cleaned dataset...")

    df = pd.read_csv(DATA_FILE)

    print("Records:", len(df))
    print("Columns:", len(df.columns))

    validate_dataset(df)

    engine = create_database_engine()

    try:

        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        print("\nPostgreSQL connection successful!")

        print(f"\nImporting into table: {TABLE_NAME}")

        df.to_sql(
            TABLE_NAME,
            engine,
            if_exists="replace",
            index=False,
            chunksize=1000,
            method="multi"
        )

        print("Import completed.")

        # Verify imported data.

        with engine.connect() as connection:

            count = connection.execute(
                text(f"SELECT COUNT(*) FROM {TABLE_NAME}")
            ).scalar_one()

            unique_ids = connection.execute(
                text(
                    f"SELECT COUNT(DISTINCT transaction_id) "
                    f"FROM {TABLE_NAME}"
                )
            ).scalar_one()

            anomalies = connection.execute(
                text(
                    f"SELECT COUNT(*) FROM {TABLE_NAME} "
                    "WHERE synthetic_anomaly = 1"
                )
            ).scalar_one()

        print("\n========== DATABASE VERIFICATION ==========")

        print("Database records:", count)
        print("Unique transaction IDs:", unique_ids)
        print("Synthetic anomalies:", anomalies)

        if (
            count == EXPECTED_ROWS
            and unique_ids == EXPECTED_ROWS
            and anomalies == 300
        ):
            print("\nSUCCESS: DATABASE VALIDATION PASSED!")
        else:
            raise ValueError(
                "Database verification failed."
            )

    except Exception as error:

        print("\nDATABASE ERROR:")
        print(error)

        raise

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
