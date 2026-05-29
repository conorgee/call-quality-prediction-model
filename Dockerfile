# Containerised serving layer for call quality predictions.
# Deployed to Kubernetes cluster alongside existing SRE monitoring infra.

FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and trained model
COPY serve.py feature_engineering.py model.joblib ./

# Expose API port
EXPOSE 8080

# Health check for K8s liveness probe
HEALTHCHECK --interval=30s --timeout=5s \
    CMD curl -f http://localhost:8080/health || exit 1

# Run the prediction service
CMD ["python", "serve.py"]
