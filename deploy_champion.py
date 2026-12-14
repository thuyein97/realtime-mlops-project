import os
import mlflow
import boto3

from mlflow import MlflowClient

MODEL_NAME = "churn-classifier"
S3_BUCKET = os.getenv("S3_BUCKET", "testhgpit")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

client = MlflowClient()

# 1. Retrieve approved champion
champion = client.get_model_version_by_alias(
    MODEL_NAME,
    "champion"
)

version = champion.version

print(f"Approved champion version: {version}")

# 2. Download deployment artifact
model_path = client.download_artifacts(
    run_id=champion.run_id,
    path="deployment/churn_model.pkl",
    dst_path="/tmp/champion-model"
)

print(f"Downloaded model: {model_path}")

# 3. Upload to version-specific S3 path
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

print(f"Successfully uploaded champion model: {model_uri}")