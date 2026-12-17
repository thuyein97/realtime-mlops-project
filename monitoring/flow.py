from prefect import flow
from monitoring.check_drift import main
from monitoring.notify import send_drift_alert


@flow(name="churn-data-drift-monitoring")
def drift_monitoring_flow():
    metrics = main()

    send_drift_alert(
        model_name="churn-classifier",
        model_version="10",
        reference_rows=metrics["reference_rows"],
        production_rows=metrics["production_rows"],
        drifted_columns=metrics["drifted_columns"],
        total_columns=metrics["total_columns"],
        drift_share=metrics["drift_share"],
        dataset_drift=metrics["dataset_drift"]
    )


if __name__ == "__main__":
    drift_monitoring_flow()