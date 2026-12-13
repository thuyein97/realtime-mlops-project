"""Train churn prediction model with MLflow experiment tracking."""

import os
import pickle
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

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
    test_size=0.2,
    random_state=42
)

# --------------------------------------------------
# 4. Start MLflow experiment
# --------------------------------------------------

with mlflow.start_run(run_name="random-forest-churn"):

    # Model parameters
    params = {
        "n_estimators": 100,
        "random_state": 42,
        "test_size": 0.2,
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
        n_estimators=100,
        random_state=42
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
    # 7. Log model to MLflow
    # --------------------------------------------------

    mlflow.sklearn.log_model(
        sk_model=model,
        name="churn-model",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )

    # --------------------------------------------------
    # 8. Save deployment model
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
    # 9. Add experiment metadata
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