import os
import yaml
import boto3

from mlflow import MlflowClient

MODEL_NAME = os.getenv("MODEL_NAME", "churn-classifier")
S3_BUCKET = os.getenv("S3_BUCKET", "testhgpit")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

INFERENCE_FILE = "k8s/inference.yaml"

client = MlflowClient()

# --------------------------------------------------
# 1. Retrieve approved model
# --------------------------------------------------

approved = client.get_model_version_by_alias(
    MODEL_NAME,
    "approved"
)

version = approved.version

print(f"Approved model version: {version}")

# --------------------------------------------------
# 2. Download deployment artifact from MLflow
# --------------------------------------------------

model_path = client.download_artifacts(
    run_id=approved.run_id,
    path="deployment/churn_model.pkl",
    dst_path="/tmp/approved-model"
)

print(f"Downloaded model: {model_path}")

# --------------------------------------------------
# 3. Upload model to versioned S3 path
# --------------------------------------------------

s3_key = f"models/churn-model/v{version}/churn_model.pkl"

s3 = boto3.client(
    "s3",
    region_name=AWS_REGION
)

s3.upload_file(
    model_path,
    S3_BUCKET,
    s3_key
)

model_uri = f"s3://{S3_BUCKET}/{s3_key}"

print(f"Uploaded model: {model_uri}")

# --------------------------------------------------
# 4. Update KServe InferenceService manifest
# --------------------------------------------------

with open(INFERENCE_FILE, "r") as f:
    manifest = yaml.safe_load(f)

manifest["spec"]["predictor"]["model"]["storageUri"] = model_uri

with open(INFERENCE_FILE, "w") as f:
    yaml.safe_dump(manifest, f, sort_keys=False)

print(f"Updated KServe manifest: {model_uri}")

# --------------------------------------------------
# 5. Export deployment information to GitHub Actions
# --------------------------------------------------

github_env = os.getenv("GITHUB_ENV")

if github_env:
    with open(github_env, "a") as f:
        f.write(f"MODEL_VERSION={version}\n")
        f.write(f"MODEL_URI={model_uri}\n")

print("Deployment preparation completed successfully!")