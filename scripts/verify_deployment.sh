#!/usr/bin/env bash

set -Eeuo pipefail

NAMESPACE="churn-model"
ISVC="churn-predictor"
SERVICE="churn-predictor-predictor"
EXPECTED_MODEL_URI="${1:?Usage: verify_deployment.sh <expected-model-uri>}"

TIMEOUT=300
START_TIME=$(date +%s)

echo "Waiting for ArgoCD to update the KServe model..."

# Wait until Kubernetes has received the expected model URI.
while true; do
    CURRENT_URI=$(kubectl get inferenceservice "$ISVC" \
        -n "$NAMESPACE" \
        -o jsonpath='{.spec.predictor.model.storageUri}' 2>/dev/null || true)

    if [[ "$CURRENT_URI" == "$EXPECTED_MODEL_URI" ]]; then
        echo "Expected model URI detected: $CURRENT_URI"
        break
    fi

    if (( $(date +%s) - START_TIME >= TIMEOUT )); then
        echo "ERROR: Timed out waiting for expected model URI."
        echo "Expected: $EXPECTED_MODEL_URI"
        echo "Current:  $CURRENT_URI"
        exit 1
    fi

    sleep 5
done

echo "Waiting for Kubernetes to observe the new generation..."

while true; do
    GENERATION=$(kubectl get inferenceservice "$ISVC" \
        -n "$NAMESPACE" \
        -o jsonpath='{.metadata.generation}')

    OBSERVED=$(kubectl get inferenceservice "$ISVC" \
        -n "$NAMESPACE" \
        -o jsonpath='{.status.observedGeneration}')

    if [[ -n "$OBSERVED" ]] && (( OBSERVED >= GENERATION )); then
        echo "New generation observed: $OBSERVED"
        break
    fi

    if (( $(date +%s) - START_TIME >= TIMEOUT )); then
        echo "ERROR: Timed out waiting for new generation."
        exit 1
    fi

    sleep 5
done

echo "Waiting for KServe readiness..."

kubectl wait \
    --namespace "$NAMESPACE" \
    --for=condition=Ready \
    inferenceservice/"$ISVC" \
    --timeout="${TIMEOUT}s"

echo "Checking model loading status..."

ACTIVE_STATE=$(kubectl get inferenceservice "$ISVC" \
    -n "$NAMESPACE" \
    -o jsonpath='{.status.modelStatus.states.activeModelState}')

if [[ "$ACTIVE_STATE" != "Loaded" ]]; then
    echo "ERROR: Model is not loaded. State: $ACTIVE_STATE"
    exit 1
fi

echo "Model loaded successfully."

# Start a temporary port-forward.
LOCAL_PORT=18080

kubectl port-forward \
    -n "$NAMESPACE" \
    "svc/$SERVICE" \
    "$LOCAL_PORT:80" \
    >/tmp/kserve-port-forward.log 2>&1 &

PORT_FORWARD_PID=$!

cleanup() {
    kill "$PORT_FORWARD_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Waiting for KServe service..."

for i in {1..30}; do
    if curl -s http://127.0.0.1:"$LOCAL_PORT"/ >/dev/null; then
        break
    fi
    sleep 2
done

echo "Running prediction smoke test..."

RESPONSE=$(curl --fail --silent --show-error \
    --max-time 30 \
    -X POST \
    "http://127.0.0.1:${LOCAL_PORT}/v1/models/${ISVC}:predict" \
    -H "Content-Type: application/json" \
    -d '{
        "instances": [
            [35, 24, 75.5, 1812.0, 3]
        ]
    }')

echo "Prediction response:"
echo "$RESPONSE"

# Validate prediction response.
python3 -c '
import json
import sys

response = json.loads(sys.argv[1])
predictions = response.get("predictions")

if not isinstance(predictions, list) or len(predictions) == 0:
    raise SystemExit("ERROR: Invalid or empty predictions response")

print("Prediction smoke test passed:", predictions)
' "$RESPONSE"

echo "=================================="
echo "DEPLOYMENT VERIFICATION PASSED"
echo "=================================="
