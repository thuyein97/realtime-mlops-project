from mlflow import MlflowClient

MODEL_NAME = "churn-classifier"

client = MlflowClient()

# Get the candidate model
candidate = client.get_model_version_by_alias(
    MODEL_NAME,
    "candidate"
)

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="approved",
    version=candidate.version
)

# Record promotion
client.set_model_version_tag(
    MODEL_NAME,
    candidate.version,
    "promotion_status",
    "approved"
)

print(f"Successfully approved version {candidate.version} to champion!")