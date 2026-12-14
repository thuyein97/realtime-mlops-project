"""Train churn prediction model with MLflow experiment tracking."""

import os
import pickle
import pandas as pd
import mlflow
import mlflow.sklearn
import yaml

from mlflow import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score


with open("config/model_config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Override model configuration
config["model"]["n_estimators"] = int(
    os.getenv("MODEL_N_ESTIMATORS", config["model"]["n_estimators"])
)

config["model"]["random_state"] = int(
    os.getenv("MODEL_RANDOM_STATE", config["model"]["random_state"])
)

config["model"]["test_size"] = float(
    os.getenv("MODEL_TEST_SIZE", config["model"]["test_size"])
)

# Override validation configuration
config["validation"]["min_accuracy"] = float(
    os.getenv("VALIDATION_MIN_ACCURACY", config["validation"]["min_accuracy"])
)

config["validation"]["min_auc_roc"] = float(
    os.getenv("VALIDATION_MIN_AUC_ROC", config["validation"]["min_auc_roc"])
)
model_config = config["model"]
validation_config = config["validation"]

# --------------------------------------------------
# 1. Configure MLflow
# --------------------------------------------------

tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

if tracking_uri:
    mlflow.set_tracking_uri(tracking_uri)

mlflow.set_experiment("churn-classification")

# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

df = pd.read_csv("data/churn_data.csv")

features = [
    "age",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_calls"
]

X = df[features]
y = df["churn"]

# --------------------------------------------------
# 3. Split dataset
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=model_config["test_size"],
    random_state=model_config["random_state"]
)

# --------------------------------------------------
# 4. Start MLflow experiment
# --------------------------------------------------

with mlflow.start_run(run_name="random-forest-churn"):

    # Model parameters
    params = {
        "n_estimators": model_config["n_estimators"],
        "random_state": model_config["random_state"],
        "test_size": model_config["test_size"],
        "min_accuracy": validation_config["min_accuracy"],
        "min_auc_roc": validation_config["min_auc_roc"],
        "model_type": "RandomForestClassifier"
    }

    mlflow.log_params(params)

    # Dataset information
    mlflow.log_param("training_rows", len(X_train))
    mlflow.log_param("testing_rows", len(X_test))
    mlflow.log_param("features", ",".join(features))

    # --------------------------------------------------
    # 5. Train model
    # --------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=model_config["n_estimators"],
        random_state=model_config["random_state"]
    )

    model.fit(X_train, y_train)

    # --------------------------------------------------
    # 6. Evaluate model
    # --------------------------------------------------

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC-ROC: {auc:.4f}")

    # Log metrics
    mlflow.log_metrics({
        "accuracy": accuracy,
        "auc_roc": auc
    })
    # --------------------------------------------------
    # 7. Model validation gate
    # --------------------------------------------------
    min_accuracy = validation_config["min_accuracy"]
    min_auc = validation_config["min_auc_roc"]

    print("\nModel Validation")
    print(f"Accuracy: {accuracy:.4f} (minimum: {min_accuracy})")
    print(f"AUC-ROC: {auc:.4f} (minimum: {min_auc})")

    if accuracy < min_accuracy or auc < min_auc:

        mlflow.set_tag("validation_status", "FAILED")

        raise ValueError(
            "Model validation failed! "
            f"Accuracy={accuracy:.4f}, "
            f"AUC-ROC={auc:.4f}"
        )

    mlflow.set_tag("validation_status", "PASSED")

    print("Model validation passed!")
    # --------------------------------------------------
    # 8. Log model to MLflow
    # --------------------------------------------------

    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name="churn-model",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )

    registered_model = mlflow.register_model(
        model_uri=model_info.model_uri,
        name="churn-classifier"
    )
    client = MlflowClient()

    client.set_registered_model_alias(
        name="churn-classifier",
        alias="candidate",
        version=registered_model.version
    )

    print(f"Registered model version: {registered_model.version}")

    # --------------------------------------------------
    # 9. Save deployment model
    # --------------------------------------------------

    os.makedirs("models", exist_ok=True)

    with open("models/churn_model.pkl", "wb") as f:
        pickle.dump(model, f)

    # Log deployment artifact separately
    mlflow.log_artifact(
        "models/churn_model.pkl",
        artifact_path="deployment"
    )

    # --------------------------------------------------
    # 10. Add experiment metadata
    # --------------------------------------------------

    mlflow.set_tags({
        "model_type": "RandomForest",
        "framework": "scikit-learn",
        "project": "realtime-mlops-project",
        "git_commit": os.getenv("GITHUB_SHA", "local"),
        "source": "github-actions" if os.getenv("GITHUB_ACTIONS") else "local"
    })

    print(f"MLflow Run ID: {mlflow.active_run().info.run_id}")

print("Model saved to models/churn_model.pkl")