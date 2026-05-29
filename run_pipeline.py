"""
End-to-end pipeline orchestrator.

Runs the full workflow:
1. Generate synthetic data (in production: query from Iceberg data lake)
2. Engineer features (rolling stats, interactions, rate of change)
3. Train and evaluate the model
4. Save serialised model ready for serving

Usage:
    python run_pipeline.py
"""

from generate_data import generate_call_telemetry
from feature_engineering import engineer_features, get_feature_columns
from train_model import train_model, save_model


def main():
    print("=" * 60)
    print("CALL QUALITY PREDICTION PIPELINE")
    print("=" * 60)

    # Step 1: Data
    print("\n[1/4] Generating call telemetry data...")
    df = generate_call_telemetry(n_calls=5000)
    print(f"      {len(df)} call records, {df['degraded'].mean():.1%} degraded")

    # Step 2: Feature Engineering
    print("\n[2/4] Engineering features...")
    df = engineer_features(df)
    feature_cols = get_feature_columns(df)
    print(f"      {len(feature_cols)} features created")

    # Step 3: Model Training
    print("\n[3/4] Training random forest classifier...")
    model, importances = train_model(df, feature_cols)

    # Step 4: Save
    print("\n[4/4] Saving model...")
    save_model(model)

    print("\n" + "=" * 60)
    print("Pipeline complete. Run 'python serve.py' to start the API.")
    print("=" * 60)


if __name__ == "__main__":
    main()
