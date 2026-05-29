# Call Quality Prediction System

A simplified, abstracted version of a production call quality prediction system.
The model predicts when call experience is likely to degrade, enabling the SRE team
to intervene proactively — before degradation hits customer satisfaction (CSAT) scores.

> **Note:** This is a demonstration implementation. The production system uses
> proprietary telemetry from an Apache Iceberg data lake containing millions of
> call records, and runs on Kubernetes.

## System Architecture

```mermaid
graph TD
    subgraph Data Layer
        A[Apache Iceberg Data Lake] -->|SQL queries| B[Raw Telemetry]
        B -->|MOS, Jitter, Packet Loss, RTT| C[Call-Level Records]
    end

    subgraph ML Pipeline
        C --> D[Feature Engineering]
        D -->|Rolling means, rate of change,<br/>interaction features| E[Training Dataset]
        E --> F[Random Forest Classifier]
        F -->|Serialised .joblib| G[Trained Model]
    end

    subgraph Serving Layer
        G --> H[REST API - Flask]
        H -->|Docker container| I[Kubernetes Cluster]
    end

    subgraph Monitoring
        I -->|Prediction metrics| J[Prometheus]
        J --> K[Grafana Dashboards]
        K -->|Alerts and risk heatmaps| L[SRE Team]
    end

    L -->|Proactive intervention| M[Prevent CSAT Impact]

    style A fill:#e1f5fe
    style F fill:#f3e5f5
    style H fill:#e8f5e9
    style K fill:#fff3e0
```

## Pipeline Flow

```mermaid
graph LR
    A[generate_data.py<br/>Synthetic telemetry] --> B[feature_engineering.py<br/>Rolling stats, interactions]
    B --> C[train_model.py<br/>Random Forest]
    C --> D[model.joblib<br/>Serialised model]
    D --> E[serve.py<br/>Flask REST API]
    E --> F[Dockerfile<br/>K8s deployment]
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (generate data, engineer features, train model)
python run_pipeline.py

# Start the prediction API
python serve.py

# Test a prediction (in another terminal)
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "mos": 3.2,
    "jitter_ms": 28.0,
    "packet_loss_pct": 2.5,
    "rtt_ms": 150.0,
    "jitter_ms_rolling_mean": 22.0,
    "packet_loss_pct_rolling_mean": 1.8,
    "rtt_ms_rolling_mean": 130.0,
    "mos_rolling_mean": 3.4,
    "jitter_ms_rate_of_change": 3.5,
    "packet_loss_pct_rate_of_change": 0.4,
    "rtt_ms_rate_of_change": 5.0,
    "jitter_x_loss": 70.0,
    "jitter_x_rtt": 4200.0,
    "jitter_volatility": 8.5
  }'
```

## Project Structure

| File | Purpose |
|------|---------|
| `generate_data.py` | Synthetic call telemetry (simulates Iceberg lake data) |
| `feature_engineering.py` | Rolling stats, rate of change, interaction features |
| `train_model.py` | Random forest training, evaluation, feature importance |
| `serve.py` | Flask REST API returning risk flag + confidence score |
| `run_pipeline.py` | End-to-end orchestrator |
| `Dockerfile` | Container for deployment to Kubernetes |

## Key Design Decisions

1. **Random Forest** — Chosen for interpretability (feature importance), strong performance
   on tabular data, and robustness to telemetry outliers. No feature scaling required.

2. **Interaction Features** — `jitter x packet_loss` is a much stronger predictor than
   either metric alone. High jitter combined with high packet loss compounds degradation
   non-linearly.

3. **Rolling Context** — A single bad call might be noise. Sustained degradation over the
   last N calls from an endpoint is a genuine signal worth alerting on.

4. **Explainability** — The API returns `top_risk_factors` alongside predictions so the
   SRE team can act on specific causes, not just an opaque score.

5. **Containerisation** — Docker ensures consistent dependencies and behaviour across
   dev/staging/production. Kubernetes handles scaling and health monitoring.
