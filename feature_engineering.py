"""
Feature engineering for call telemetry prediction.

Key insight: individual metrics in isolation are weak predictors.
The real signal comes from:
1. Rolling context - how metrics trend over recent calls per endpoint
2. Rate of change - sudden shifts matter more than absolute values
3. Interaction features - jitter x packet_loss compounds degradation
"""

import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Create predictive features from raw call telemetry.

    Args:
        df: Raw call telemetry DataFrame (sorted by timestamp).
        window: Rolling window size for temporal features.

    Returns:
        DataFrame with engineered features added.
    """
    df = df.sort_values(["endpoint_id", "timestamp"]).copy()

    # --- Rolling averages per endpoint (recent call context) ---
    # A single call with high jitter might be noise.
    # Sustained high jitter over the last N calls is a real signal.
    for col in ["jitter_ms", "packet_loss_pct", "rtt_ms", "mos"]:
        df[f"{col}_rolling_mean"] = (
            df.groupby("endpoint_id")[col]
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )

    # --- Rate of change (slope over window) ---
    # Captures whether metrics are getting worse, not just bad.
    for col in ["jitter_ms", "packet_loss_pct", "rtt_ms"]:
        df[f"{col}_rate_of_change"] = (
            df.groupby("endpoint_id")[col]
            .transform(lambda x: x.diff().rolling(window, min_periods=1).mean())
        )

    # --- Interaction features ---
    # High jitter + high packet loss has a compounding effect on experience
    # that's much worse than either metric alone.
    df["jitter_x_loss"] = df["jitter_ms"] * df["packet_loss_pct"]
    df["jitter_x_rtt"] = df["jitter_ms"] * df["rtt_ms"]

    # --- Volatility (standard deviation over window) ---
    # Unstable connections are worse than consistently mediocre ones
    df["jitter_volatility"] = (
        df.groupby("endpoint_id")["jitter_ms"]
        .transform(lambda x: x.rolling(window, min_periods=1).std())
    )

    # Fill any NaN from rolling calculations
    df = df.fillna(0)

    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return the list of columns to use as model features."""
    exclude = ["call_id", "endpoint_id", "timestamp", "degraded"]
    return [col for col in df.columns if col not in exclude]


if __name__ == "__main__":
    from generate_data import generate_call_telemetry

    df = generate_call_telemetry()
    df = engineer_features(df)
    features = get_feature_columns(df)
    print(f"Engineered {len(features)} features:")
    for f in features:
        print(f"  - {f}")
