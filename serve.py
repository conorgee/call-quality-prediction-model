"""
REST API for call quality predictions.

Serves the trained model via a simple Flask API. The SRE team sends
current telemetry for a call/endpoint and receives back:
- risk_flag: boolean indicating predicted degradation
- confidence: model's probability estimate (0.0 - 1.0)
- top_risk_factors: most important features driving the prediction

In production, this is containerised (Docker) and deployed to Kubernetes.
Prometheus scrapes the /metrics endpoint, feeding into Grafana dashboards
where the SRE team monitors call quality across regions.
"""

from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd
from feature_engineering import get_feature_columns

app = Flask(__name__)

# Load serialised model at startup
model = None


def load_model(path: str = "model.joblib"):
    global model
    model = joblib.load(path)
    print(f"Model loaded from {path}")


@app.route("/predict", methods=["POST"])
def predict():
    """Predict call quality degradation risk.

    Expects JSON with telemetry features:
    {
        "mos": 3.5,
        "jitter_ms": 25.0,
        "packet_loss_pct": 2.1,
        "rtt_ms": 120.0,
        ...
    }

    Returns:
    {
        "risk_flag": true,
        "confidence": 0.87,
        "top_risk_factors": ["jitter_x_loss", "jitter_ms_rolling_mean", ...]
    }
    """
    data = request.get_json()

    if not data:
        return jsonify({"error": "No input data provided"}), 400

    # Build feature vector from input
    feature_cols = get_feature_columns(
        pd.DataFrame(columns=list(data.keys()) + ["call_id", "endpoint_id", "timestamp", "degraded"])
    )

    # Create DataFrame with expected features, filling missing with 0
    features = pd.DataFrame([data])
    for col in feature_cols:
        if col not in features.columns:
            features[col] = 0

    features = features[feature_cols]

    # Get prediction and probability
    probability = model.predict_proba(features)[0][1]
    risk_flag = bool(probability >= 0.5)

    # Get top contributing features for explainability
    feature_importances = dict(zip(feature_cols, model.feature_importances_))
    top_factors = sorted(feature_importances, key=feature_importances.get, reverse=True)[:3]

    return jsonify({
        "risk_flag": risk_flag,
        "confidence": round(float(probability), 3),
        "top_risk_factors": top_factors,
    })


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint for Kubernetes liveness probes."""
    return jsonify({"status": "healthy", "model_loaded": model is not None})


if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=8080, debug=False)
