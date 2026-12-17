import os
from pathlib import Path

import pandas as pd
import psycopg2
import matplotlib.pyplot as plt
from dotenv import load_dotenv

# Load database configuration from your .env file
load_dotenv()

DATABASE_URL = os.environ["DATABASE_URL"]

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
REFERENCE_FILE = PROJECT_DIR / "data" / "churn_data.csv"
REPORT_DIR = PROJECT_DIR / "monitoring" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Features to compare
FEATURES = [
    "age",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
]


def load_reference_data():
    """Load original training data."""
    df = pd.read_csv(REFERENCE_FILE)
    return df[FEATURES].copy()


def load_production_data():
    """Load prediction input data from PostgreSQL."""
    query = """
        SELECT
            age,
            tenure_months,
            monthly_charges,
            total_charges,
            num_support_calls
        FROM prediction_logs
        ORDER BY prediction_time DESC
        LIMIT 1000;
    """

    with psycopg2.connect(DATABASE_URL) as conn:
        df = pd.read_sql_query(query, conn)

    return df[FEATURES].copy()


def compare_statistics(reference, production):
    """Compare descriptive statistics."""
    rows = []

    for feature in FEATURES:
        for dataset_name, dataset in [
            ("Reference", reference),
            ("Production", production),
        ]:
            stats = dataset[feature].describe()

            rows.append({
                "feature": feature,
                "dataset": dataset_name,
                "count": stats["count"],
                "mean": stats["mean"],
                "median": dataset[feature].median(),
                "std": dataset[feature].std(),
                "min": stats["min"],
                "max": stats["max"],
            })

    result = pd.DataFrame(rows)

    output_file = REPORT_DIR / "distribution_statistics.csv"
    result.to_csv(output_file, index=False)

    print("\n=== Distribution Statistics ===")
    print(result.round(2).to_string(index=False))
    print(f"\nSaved statistics to: {output_file}")


def plot_distributions(reference, production):
    """Generate a reference vs production histogram for each feature."""

    for feature in FEATURES:
        plt.figure(figsize=(9, 5))

        plt.hist(
            reference[feature].dropna(),
            bins=20,
            density=True,
            alpha=0.5,
            label="Reference",
        )

        plt.hist(
            production[feature].dropna(),
            bins=20,
            density=True,
            alpha=0.5,
            label="Production",
        )

        plt.axvline(
            reference[feature].median(),
            linestyle="--",
            label="Reference median",
        )

        plt.axvline(
            production[feature].median(),
            linestyle=":",
            label="Production median",
        )

        plt.title(f"{feature}: Reference vs Production")
        plt.xlabel(feature)
        plt.ylabel("Density")
        plt.legend()
        plt.tight_layout()

        output_file = REPORT_DIR / f"{feature}_distribution.png"
        plt.savefig(output_file)
        plt.close()

        print(f"Saved plot: {output_file}")


def main():
    reference = load_reference_data()
    production = load_production_data()

    print(f"Reference records: {len(reference)}")
    print(f"Production records: {len(production)}")

    if production.empty:
        raise ValueError("No production prediction records found.")

    compare_statistics(reference, production)
    plot_distributions(reference, production)


if __name__ == "__main__":
    main()
