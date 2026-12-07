
import os
import sys
import pandas as pd

from pathlib import Path
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# ==========================================
# BANK OPERATIONS INTELLIGENCE
# PHASE 4 - SQL ANALYTICS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DB_USER = "postgres"
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = "localhost"
DB_PORT = 5432
DB_NAME = "bank_operations"
DB_TABLE = "transactions_v3"

REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def create_database_engine():

    if not DB_PASSWORD:
        raise ValueError(
            "DB_PASSWORD environment variable is missing."
        )

    database_url = URL.create(
        drivername="postgresql+psycopg",
        username=DB_USER,
        password=DB_PASSWORD,
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME
    )

    return create_engine(database_url)


def run_analysis(engine, title, query, filename):

    print("\n" + "=" * 70)
    print(title.upper())
    print("=" * 70)

    with engine.connect() as connection:
        result = pd.read_sql(text(query), connection)

    print(result.to_string(index=False))

    output_path = REPORT_DIR / filename
    result.to_csv(output_path, index=False)

    print(f"\nSaved: {output_path}")

    return result


def main():

    print("\nBANK OPERATIONS INTELLIGENCE")
    print("PHASE 4 - SQL ANALYTICS")
    print("=" * 70)

    engine = create_database_engine()

    try:

        with engine.connect() as connection:
            connection.execute(
                text("SELECT COUNT(*) FROM transactions_v3")
            )

        print("\nPostgreSQL connection successful!")
        print("Analysis table: transactions_v3")

        # 1. Overall transaction KPIs
        run_analysis(
            engine,
            "Overall Transaction KPIs",
            """
            SELECT
                COUNT(*) AS total_transactions,
                COUNT(DISTINCT customer_id) AS unique_customers,
                ROUND(SUM(amount)::numeric, 2)
                    AS total_transaction_value,
                ROUND(AVG(amount)::numeric, 2)
                    AS average_transaction_value,
                ROUND(MAX(amount)::numeric, 2)
                    AS highest_transaction,
                COUNT(*) FILTER (
                    WHERE synthetic_anomaly = 1
                ) AS synthetic_anomaly_count
            FROM transactions_v3;
            """,
            "overall_kpis_v3.csv"
        )

        # 2. Channel performance
        run_analysis(
            engine,
            "Transaction Analysis By Channel",
            """
            SELECT
                channel,
                COUNT(*) AS transaction_count,
                ROUND(SUM(amount)::numeric, 2) AS total_value,
                ROUND(AVG(amount)::numeric, 2) AS average_value,
                ROUND(
                    COUNT(*) * 100.0 /
                    SUM(COUNT(*)) OVER (), 2
                ) AS transaction_percentage
            FROM transactions_v3
            GROUP BY channel
            ORDER BY total_value DESC;
            """,
            "channel_analysis_v3.csv"
        )

        # 3. Merchant category analysis
        run_analysis(
            engine,
            "Merchant Category Analysis",
            """
            SELECT
                merchant_category,
                COUNT(*) AS transaction_count,
                ROUND(SUM(amount)::numeric, 2) AS total_value,
                ROUND(AVG(amount)::numeric, 2) AS average_value
            FROM transactions_v3
            GROUP BY merchant_category
            ORDER BY total_value DESC;
            """,
            "merchant_analysis_v3.csv"
        )

        # 4. Monthly transaction trends
        # transaction_date is currently stored as TEXT.
        run_analysis(
            engine,
            "Monthly Transaction Trends",
            """
            SELECT
                DATE_TRUNC(
                    'month',
                    transaction_date::timestamp
                )::date AS transaction_month,
                COUNT(*) AS transaction_count,
                ROUND(SUM(amount)::numeric, 2) AS total_value,
                ROUND(AVG(amount)::numeric, 2) AS average_value
            FROM transactions_v3
            GROUP BY DATE_TRUNC(
                'month',
                transaction_date::timestamp
            )
            ORDER BY transaction_month;
            """,
            "monthly_trends_v3.csv"
        )

        # 5. International transaction analysis
        run_analysis(
            engine,
            "International Transaction Analysis",
            """
            SELECT
                is_international,
                COUNT(*) AS transaction_count,
                ROUND(SUM(amount)::numeric, 2) AS total_value,
                ROUND(AVG(amount)::numeric, 2) AS average_value,
                ROUND(
                    COUNT(*) * 100.0 /
                    SUM(COUNT(*)) OVER (), 2
                ) AS transaction_percentage
            FROM transactions_v3
            GROUP BY is_international
            ORDER BY is_international;
            """,
            "international_analysis_v3.csv"
        )

        # 6. Top 10 customers
        run_analysis(
            engine,
            "Top 10 Customers By Transaction Value",
            """
            SELECT
                customer_id,
                COUNT(*) AS transaction_count,
                ROUND(SUM(amount)::numeric, 2) AS total_value,
                ROUND(AVG(amount)::numeric, 2) AS average_value
            FROM transactions_v3
            GROUP BY customer_id
            ORDER BY total_value DESC
            LIMIT 10;
            """,
            "top_customers_v3.csv"
        )

        # 7. Synthetic anomaly summary
        run_analysis(
            engine,
            "Synthetic Anomaly Analysis",
            """
            SELECT
                synthetic_anomaly,
                COUNT(*) AS transaction_count,
                ROUND(AVG(amount)::numeric, 2) AS average_amount,
                ROUND(MIN(amount)::numeric, 2) AS minimum_amount,
                ROUND(MAX(amount)::numeric, 2) AS maximum_amount
            FROM transactions_v3
            GROUP BY synthetic_anomaly
            ORDER BY synthetic_anomaly;
            """,
            "anomaly_analysis_v3.csv"
        )

        # 8. Breakdown by synthetic anomaly type
        run_analysis(
            engine,
            "Anomaly Breakdown By Type",
            """
            SELECT
                anomaly_type,
                COUNT(*) AS transaction_count,
                ROUND(AVG(amount)::numeric, 2) AS average_amount,
                ROUND(SUM(amount)::numeric, 2) AS total_value
            FROM transactions_v3
            WHERE synthetic_anomaly = 1
            GROUP BY anomaly_type
            ORDER BY transaction_count DESC;
            """,
            "anomaly_type_analysis_v3.csv"
        )

        # 9. Transaction activity by hour
        run_analysis(
            engine,
            "Transaction Activity By Hour",
            """
            SELECT
                transaction_hour,
                COUNT(*) AS transaction_count,
                ROUND(SUM(amount)::numeric, 2) AS total_value,
                ROUND(AVG(amount)::numeric, 2) AS average_value
            FROM transactions_v3
            GROUP BY transaction_hour
            ORDER BY transaction_hour;
            """,
            "hourly_activity_v3.csv"
        )

        # 10. Transaction activity by day
        run_analysis(
            engine,
            "Transaction Activity By Day",
            """
            SELECT
                transaction_day,
                COUNT(*) AS transaction_count,
                ROUND(SUM(amount)::numeric, 2) AS total_value
            FROM transactions_v3
            GROUP BY transaction_day
            ORDER BY transaction_day;
            """,
            "daily_activity_v3.csv"
        )

        print("\n" + "=" * 70)
        print("PHASE 4 SQL ANALYTICS COMPLETED SUCCESSFULLY!")
        print(f"Reports saved in: {REPORT_DIR}")
        print("=" * 70)

    except Exception as error:

        print("\nANALYSIS ERROR:")
        print(f"{type(error).__name__}: {error}")
        raise

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
