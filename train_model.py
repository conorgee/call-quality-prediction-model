"""
Train a Random Forest classifier for call quality prediction.

Why Random Forest?
- Strong performance on tabular/telemetry data
- Feature importance out of the box (explainability for SRE team)
- Handles non-linear interactions between features naturally
- Robust to outliers in telemetry data
- No feature scaling required
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib


def train_model(df: pd.DataFrame, feature_cols: list, target: str = "degraded"):
    """Train and evaluate a random forest classifier.

    Args:
        df: DataFrame with engineered features.
        feature_cols: List of feature column names.
        target: Target column name.

    Returns:
        Trained model and feature importances.
    """
    X = df[feature_cols]
    y = df[target]

    # Stratified split preserves class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train random forest
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,             # prevent overfitting on telemetry noise
        min_samples_leaf=10,      # require meaningful sample size per leaf
        class_weight="balanced",  # handle class imbalance
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)
    print(f"\nROC-AUC: {roc_auc_score(y_test, y_proba):.3f}")
    print(f"\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=["healthy", "degraded"]))

    # Feature importance - key for explainability
    importances = pd.Series(
        model.feature_importances_, index=feature_cols
    ).sort_values(ascending=False)

    print("Top 10 Feature Importances:")
    print("-" * 40)
    for feat, imp in importances.head(10).items():
        print(f"  {feat:<30} {imp:.4f}")

    return model, importances


def save_model(model, path: str = "model.joblib"):
    """Serialise trained model to disk."""
    joblib.dump(model, path)
    print(f"\nModel saved to {path}")


if __name__ == "__main__":
    from generate_data import generate_call_telemetry
    from feature_engineering import engineer_features, get_feature_columns

    df = generate_call_telemetry()
    df = engineer_features(df)
    features = get_feature_columns(df)

    model, importances = train_model(df, features)
    save_model(model)
