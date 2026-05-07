"""Test that the score is monotonic in its two input features."""

from __future__ import annotations

import pandas as pd

from cold_start_abuse_scorer import generate_sample, score


def test_score_in_zero_to_one_range() -> None:
    df = generate_sample(n=500, seed=11)
    out = score(df)
    assert (out["risk_score"] >= 0.0).all()
    assert (out["risk_score"] <= 1.0).all()


def test_score_monotonic_in_excess_ratio() -> None:
    """Holding prior_event_count constant, larger excess_ratio should produce a >= score."""
    rows = []
    for i in range(50):
        excess = i * 0.01  # 0.00, 0.01, ..., 0.49
        rows.append(
            {
                "entity_id": f"E_{i:04d}",
                "total_activity_count": 20,
                "prior_event_count": 5,
                "prior_event_value": 100.0,
                "expected_event_rate": 0.05,
                "observed_event_rate": 0.05 + excess,
            }
        )
    df = pd.DataFrame(rows)
    out = score(df).set_index("entity_id")
    sorted_ids = sorted(df["entity_id"])
    risk_series = out.loc[sorted_ids, "risk_score"]
    # Monotonic non-decreasing.
    diffs = risk_series.diff().dropna()
    assert (diffs >= -1e-9).all(), "score must be monotonic non-decreasing in excess_ratio"


def test_score_monotonic_in_prior_count() -> None:
    """Holding excess_ratio constant, larger prior_event_count should produce a >= score."""
    rows = []
    for i in range(30):
        rows.append(
            {
                "entity_id": f"E_{i:04d}",
                "total_activity_count": 20,
                "prior_event_count": i,
                "prior_event_value": 100.0,
                "expected_event_rate": 0.05,
                "observed_event_rate": 0.15,  # constant excess
            }
        )
    df = pd.DataFrame(rows)
    out = score(df).set_index("entity_id")
    sorted_ids = sorted(df["entity_id"])
    risk_series = out.loc[sorted_ids, "risk_score"]
    diffs = risk_series.diff().dropna()
    assert (diffs >= -1e-9).all(), "score must be monotonic non-decreasing in prior_event_count"


def test_negative_excess_clipped_to_zero() -> None:
    """If observed < expected, treat excess as 0 (no negative contribution to score)."""
    df = pd.DataFrame(
        [
            {
                "entity_id": "E_0001",
                "total_activity_count": 20,
                "prior_event_count": 0,
                "prior_event_value": 0.0,
                "expected_event_rate": 0.10,
                "observed_event_rate": 0.02,
            },
            {
                "entity_id": "E_0002",
                "total_activity_count": 20,
                "prior_event_count": 0,
                "prior_event_value": 0.0,
                "expected_event_rate": 0.10,
                "observed_event_rate": 0.10,  # exactly at expected
            },
        ]
    )
    out = score(df)
    # Both have the same effective "no excess" → same percentile rank ties.
    assert out["risk_score"].iloc[0] == out["risk_score"].iloc[1]
