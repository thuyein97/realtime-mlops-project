import os
import psycopg2
import pandas as pd

from dotenv import load_dotenv
from evidently import Report
from evidently.presets import DataDriftPreset

load_dotenv()

DATABASE_URL = os.environ["DATABASE_URL"]

MODEL_NAME = "churn-classifier"
MODEL_VERSION = os.getenv("MODEL_VERSION", "10")

FEATURES = [
    "age",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
]


def get_reference_data():
    return pd.read_csv("data/churn_data.csv")[FEATURES]


def get_current_data():
    query = """
        SELECT
            age,
            tenure_months,
            monthly_charges,
            total_charges,
            num_support_calls
        FROM prediction_logs
        ORDER BY prediction_time DESC
        LIMIT 1000
    """

    with psycopg2.connect(DATABASE_URL) as conn:
        return pd.read_sql(query, conn)


def save_monitoring_metrics(
    reference_rows,
    production_rows,
    drift_detected,
    drifted_columns,
    total_columns,
    drift_share,
    report_path,
):
    query = """
        INSERT INTO monitoring_metrics (
            model_name,
            model_version,
            reference_rows,
            production_rows,
            drift_detected,
            drifted_columns,
            total_columns,
            drift_share,
            report_path
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    with psycopg2.connect(DATABASE_URL) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                query,
                (
                    MODEL_NAME,
                    MODEL_VERSION,
                    reference_rows,
                    production_rows,
                    drift_detected,
                    drifted_columns,
                    total_columns,
                    drift_share,
                    report_path,
                ),
            )

    print("Monitoring metrics saved to PostgreSQL.")


def main():
    reference_data = get_reference_data()
    current_data = get_current_data()

    if len(current_data) < 30:
        raise ValueError(
            "Not enough production predictions for drift monitoring."
        )

    report = Report([
        DataDriftPreset()
    ])

    result = report.run(
        reference_data=reference_data,
        current_data=current_data,
    )

    # Extract drift summary from Evidently
    result_data = result.dict()

    drift_summary = next(
        metric["value"]
        for metric in result_data["metrics"]
        if metric["metric_name"].startswith("DriftedColumnsCount")
    )

    drifted_columns = int(drift_summary["count"])
    drift_share = float(drift_summary["share"])
    total_columns = len(FEATURES)

    # Overall drift decision uses Evidently's configured threshold (0.5)
    drift_detected = drift_share >= 0.5

    # Generate HTML report
    os.makedirs("monitoring/reports", exist_ok=True)

    report_path = "monitoring/reports/data_drift.html"

    result.save_html(report_path)

    # Save metrics to PostgreSQL
    save_monitoring_metrics(
        reference_rows=len(reference_data),
        production_rows=len(current_data),
        drift_detected=drift_detected,
        drifted_columns=drifted_columns,
        total_columns=total_columns,
        drift_share=drift_share,
        report_path=report_path,
    )

    print("\nDrift monitoring completed.")
    print(f"Reference records: {len(reference_data)}")
    print(f"Production records: {len(current_data)}")
    print(f"Drifted columns: {drifted_columns}/{total_columns}")
    print(f"Drift share: {drift_share:.2%}")
    print(f"Dataset drift detected: {drift_detected}")

    return {
        "reference_rows": len(reference_data),
        "production_rows": len(current_data),
        "drifted_columns": drifted_columns,
        "total_columns": total_columns,
        "drift_share": drift_share,
        "dataset_drift": drift_detected
    }

if __name__ == "__main__":
    main()