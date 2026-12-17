import os
import requests
from dotenv import load_dotenv

load_dotenv()

SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL")


def send_drift_alert(
    model_name,
    model_version,
    reference_rows,
    production_rows,
    drifted_columns,
    total_columns,
    drift_share,
    dataset_drift
):
    if dataset_drift:
        status = "🔴 CRITICAL"
        message = "Dataset drift detected!"
    elif drift_share >= 0.30:
        status = "🟡 WARNING"
        message = "Feature drift exceeds the 30% threshold."
    else:
        status = "🟢 NORMAL"
        message = "No significant drift detected."

    payload = {
        "text": (
            f"*Churn Model Drift Monitoring*\n"
            f"Status: {status}\n"
            f"Message: {message}\n\n"
            f"Model: {model_name}\n"
            f"Version: {model_version}\n"
            f"Reference records: {reference_rows}\n"
            f"Production records: {production_rows}\n"
            f"Drifted columns: {drifted_columns}/{total_columns}\n"
            f"Drift share: {drift_share:.2%}\n"
            f"Dataset drift detected: {dataset_drift}"
        )
    }

    if not SLACK_WEBHOOK_URL:
        raise ValueError("SLACK_WEBHOOK_URL is not configured.")

    response = requests.post(
        SLACK_WEBHOOK_URL,
        json=payload,
        timeout=10
    )

    response.raise_for_status()

    print(f"Slack alert sent: {status}")