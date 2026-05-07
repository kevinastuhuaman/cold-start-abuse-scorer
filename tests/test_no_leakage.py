"""Test that score() refuses to consume post-event outcome variables.

This is the most important invariant in the package. Production fraud scorers fail
silently when an outcome variable accidentally leaks into the input. They look
amazing in evaluation and useless in deployment. We fail loudly instead.
"""

from __future__ import annotations

import pandas as pd
import pytest

from cold_start_abuse_scorer import generate_sample, score


@pytest.mark.parametrize(
    "leaky_column",
    [
        "approved_event_count",
        "approved_event_value",
        "is_resolved",
        "resolution",
        "outcome",
        "label",
        "is_abuse",
        "is_fraud",
    ],
)
def test_score_rejects_outcome_columns(leaky_column: str) -> None:
    """Any forbidden outcome column in the input must raise ValueError."""
    df = generate_sample(n=50, seed=1)
    df[leaky_column] = 0  # accidental leakage

    with pytest.raises(ValueError, match="forbidden outcome columns"):
        score(df)


def test_score_does_not_use_prior_event_value_in_features() -> None:
    """prior_event_value is only used by the support floor, never by the score itself.

    Verify by injecting wildly different prior_event_value into two otherwise-identical
    DataFrames. The risk_score column must be identical (only cold_start may differ).
    """
    base = generate_sample(n=200, seed=2)

    a = base.copy()
    b = base.copy()
    b["prior_event_value"] = b["prior_event_value"] * 100.0  # huge change

    sa = score(a).sort_values("entity_id").reset_index(drop=True)
    sb = score(b).sort_values("entity_id").reset_index(drop=True)

    pd.testing.assert_series_equal(sa["risk_score"], sb["risk_score"])


def test_score_works_on_minimal_required_columns() -> None:
    """Score should accept any DataFrame with the 6 required columns, no extras needed."""
    df = generate_sample(n=20, seed=3)
    minimal = df[
        [
            "entity_id",
            "total_activity_count",
            "prior_event_count",
            "prior_event_value",
            "expected_event_rate",
            "observed_event_rate",
        ]
    ]
    result = score(minimal)
    assert len(result) == 20
    assert set(result.columns) == {"entity_id", "risk_score", "cold_start"}


def test_score_raises_on_missing_columns() -> None:
    """Missing required columns should raise KeyError clearly."""
    df = pd.DataFrame({"entity_id": ["E_0001"], "total_activity_count": [1]})
    with pytest.raises(KeyError, match="missing required columns"):
        score(df)
