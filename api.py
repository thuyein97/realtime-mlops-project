import os
import logging

import requests
import psycopg2

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Churn Prediction API")

DATABASE_URL = os.environ["DATABASE_URL"]
KSERVE_URL = os.getenv("KSERVE_URL", "http://127.0.0.1:8080")
MODEL_NAME = os.getenv("MODEL_NAME", "churn-classifier")
MODEL_VERSION = os.getenv("MODEL_VERSION", "unknown")


class CustomerData(BaseModel):
    age: int
    tenure_months: int
    monthly_charges: float
    total_charges: float
    num_support_calls: int


def get_db_connection():
    return psycopg2.connect(DATABASE_URL)


def log_prediction(data, prediction, probability):
    query = """
        INSERT INTO prediction_logs (
            model_name,
            model_version,
            age,
            tenure_months,
            monthly_charges,
            total_charges,
            num_support_calls,
            prediction,
            churn_probability
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                query,
                (
                    MODEL_NAME,
                    MODEL_VERSION,
                    data.age,
                    data.tenure_months,
                    data.monthly_charges,
                    data.total_charges,
                    data.num_support_calls,
                    prediction,
                    probability,
                ),
            )


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(data: CustomerData):

    features = [[
        data.age,
        data.tenure_months,
        data.monthly_charges,
        data.total_charges,
        data.num_support_calls,
    ]]

    try:
        response = requests.post(
            f"{KSERVE_URL}/v1/models/churn-predictor:predict",
            json={"instances": features},
            timeout=30,
        )

        response.raise_for_status()
        result = response.json()

        predictions = result.get("predictions")

        if not isinstance(predictions, list) or len(predictions) != 1:
            raise ValueError("Unexpected KServe prediction response")

        prediction = int(predictions[0])

        # KServe's current response returns predictions only.
        # Probability logging will be added after we expose predict_proba.
        probability = None

        try:
            log_prediction(data, prediction, probability)
        except Exception:
            logger.exception("Failed to save prediction to PostgreSQL")
            raise HTTPException(
                status_code=500,
                detail="Prediction succeeded but logging failed",
            )

        return {
            "churn": prediction,
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
        }

    except requests.RequestException:
        logger.exception("KServe request failed")
        raise HTTPException(
            status_code=502,
            detail="Prediction service unavailable",
        )

    except ValueError as exc:
        logger.exception("Invalid KServe response")
        raise HTTPException(status_code=502, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)