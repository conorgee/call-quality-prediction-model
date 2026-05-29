"""
Generate synthetic call telemetry data.

In production, this data comes from an Apache Iceberg data lake containing
millions of call records. Each row is a call-level record with telemetry
metrics attached. Labels are derived from historical CSAT scores and
support ticket data.

This script simulates that shape with realistic distributions.
"""

import numpy as np
import pandas as pd


def generate_call_telemetry(n_calls: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic call telemetry records with degradation labels.

    Args:
        n_calls: Number of call records to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns: call_id, endpoint_id, timestamp,
        mos, jitter_ms, packet_loss_pct, rtt_ms, degraded (label).
    """
    rng = np.random.default_rng(seed)

    # Simulate 50 endpoints (clients/regions)
    endpoint_ids = rng.integers(1, 51, size=n_calls)

    # Generate base telemetry metrics with realistic ranges
    # MOS (Mean Opinion Score): 1.0 - 5.0, higher is better
    mos = rng.normal(loc=4.0, scale=0.5, size=n_calls).clip(1.0, 5.0)

    # Jitter (ms): typically 0-50ms, spikes indicate instability
    jitter_ms = rng.exponential(scale=8.0, size=n_calls).clip(0, 100)

    # Packet loss (%): typically 0-5%, higher means degraded quality
    packet_loss_pct = rng.exponential(scale=0.8, size=n_calls).clip(0, 20)

    # Round-trip time (ms): typically 20-200ms
    rtt_ms = rng.normal(loc=80, scale=30, size=n_calls).clip(10, 500)

    # Generate timestamps over 30 days
    base_time = pd.Timestamp("2024-01-01")
    timestamps = [base_time + pd.Timedelta(minutes=int(x))
                  for x in sorted(rng.integers(0, 43200, size=n_calls))]

    # Create degradation labels based on telemetry thresholds
    # In production, these come from CSAT scores and support tickets
    degraded = (
        (mos < 3.2) |
        (jitter_ms > 30) |
        (packet_loss_pct > 3.0) |
        ((jitter_ms > 15) & (packet_loss_pct > 1.5))  # compounding effect
    ).astype(int)

    df = pd.DataFrame({
        "call_id": range(1, n_calls + 1),
        "endpoint_id": endpoint_ids,
        "timestamp": timestamps,
        "mos": np.round(mos, 2),
        "jitter_ms": np.round(jitter_ms, 2),
        "packet_loss_pct": np.round(packet_loss_pct, 2),
        "rtt_ms": np.round(rtt_ms, 2),
        "degraded": degraded,
    })

    return df


if __name__ == "__main__":
    df = generate_call_telemetry()
    print(f"Generated {len(df)} call records")
    print(f"Degradation rate: {df['degraded'].mean():.1%}")
    print(f"\nSample records:")
    print(df.head(10).to_string(index=False))
    df.to_csv("call_telemetry.csv", index=False)
    print("\nSaved to call_telemetry.csv")
