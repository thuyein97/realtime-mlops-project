import yaml
import os
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.exceptions import RestException

# Load configuration
with open("config/model_config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Override promotion configuration
config["promotion"]["min_accuracy"] = float(
    os.getenv(
        "PROMOTION_MIN_ACCURACY",
        config["promotion"]["min_accuracy"]
    )
)

config["promotion"]["min_auc_roc"] = float(
    os.getenv(
        "PROMOTION_MIN_AUC_ROC",
        config["promotion"]["min_auc_roc"]
    )
)

config["promotion"]["require_improvement"] = (
    os.getenv(
        "PROMOTION_REQUIRE_IMPROVEMENT",
        str(config["promotion"]["require_improvement"])
    ).lower() == "true"
)

promotion_config = config["promotion"]

MODEL_NAME = "churn-classifier"

client = MlflowClient()

# Get candidate model
candidate = client.get_model_version_by_alias(
    MODEL_NAME,
    "candidate"
)

candidate_run = client.get_run(candidate.run_id)
candidate_metrics = candidate_run.data.metrics

candidate_accuracy = candidate_metrics["accuracy"]
candidate_auc = candidate_metrics["auc_roc"]

print(f"Candidate version: {candidate.version}")
print(f"Candidate accuracy: {candidate_accuracy:.4f}")
print(f"Candidate AUC-ROC: {candidate_auc:.4f}")

# Check promotion thresholds
if candidate_accuracy < promotion_config["min_accuracy"]:
    raise ValueError("Candidate failed promotion: accuracy too low")

if candidate_auc < promotion_config["min_auc_roc"]:
    raise ValueError("Candidate failed promotion: AUC-ROC too low")

# Check whether a champion already exists
try:
    champion = client.get_model_version_by_alias(
        MODEL_NAME,
        "champion"
    )

    champion_run = client.get_run(champion.run_id)
    champion_auc = champion_run.data.metrics["auc_roc"]

    print(f"Current champion version: {champion.version}")
    print(f"Current champion AUC-ROC: {champion_auc:.4f}")

    if promotion_config["require_improvement"]:
        if candidate_auc <= champion_auc:
            raise ValueError(
                "Candidate did not outperform the current champion"
            )

except RestException as e:
    if "alias champion not found" not in str(e).lower():
        raise

    print("No existing champion. This is the initial promotion.")
    print("Candidate is eligible for production approval.")