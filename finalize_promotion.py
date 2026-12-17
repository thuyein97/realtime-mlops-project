import os
from datetime import datetime, timezone

from mlflow import MlflowClient


MLFLOW_TRACKING_URI = os.environ["MLFLOW_TRACKING_URI"]
MODEL_NAME = os.getenv("MODEL_NAME", "churn-classifier")
EXPECTED_VERSION = os.environ["MODEL_VERSION"]

client = MlflowClient(
    tracking_uri=MLFLOW_TRACKING_URI
)

# Get the approved model
approved_model = client.get_model_version_by_alias(
    MODEL_NAME,
    "approved"
)

# Safety check: ensure this is the version we just deployed
if approved_model.version != EXPECTED_VERSION:
    raise RuntimeError(
        f"Version mismatch! "
        f"Expected {EXPECTED_VERSION}, "
        f"but approved alias points to {approved_model.version}"
    )

# Update champion alias only after deployment verification
client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=approved_model.version
)

# Update model metadata
client.set_model_version_tag(
    MODEL_NAME,
    approved_model.version,
    "promotion_status",
    "deployed"
)

client.set_model_version_tag(
    MODEL_NAME,
    approved_model.version,
    "deployment_verified",
    "true"
)

print(
    f"Successfully promoted model {MODEL_NAME} "
    f"version {approved_model.version} to champion."
)