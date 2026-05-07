"""Test that rank() returns stable, sorted output."""

from __future__ import annotations

import pandas as pd
import pytest

from cold_start_abuse_scorer import generate_sample, rank, score


def test_rank_returns_top_n_descending() -> None:
    df = generate_sample(n=200, seed=21)
    scores = score(df)
    top10 = rank(scores, n=10)
    assert len(top10) == 10
    # Sorted descending by risk_score.
    assert list(top10["risk_score"]) == sorted(top10["risk_score"], reverse=True)


def test_rank_n_zero_returns_empty() -> None:
    df = generate_sample(n=100, seed=22)
    scores = score(df)
    out = rank(scores, n=0)
    assert len(out) == 0


def test_rank_n_larger_than_population_returns_all() -> None:
    df = generate_sample(n=50, seed=23)
    scores = score(df)
    out = rank(scores, n=500)
    assert len(out) == 50  # capped at population size


def test_rank_ties_broken_by_entity_id_ascending() -> None:
    """When multiple entities have identical risk_score, ties break by entity_id asc."""
    scores = pd.DataFrame(
        [
            {"entity_id": "E_0003", "risk_score": 0.9, "cold_start": False},
            {"entity_id": "E_0001", "risk_score": 0.9, "cold_start": False},
            {"entity_id": "E_0002", "risk_score": 0.9, "cold_start": False},
            {"entity_id": "E_0004", "risk_score": 0.5, "cold_start": False},
        ]
    )
    top3 = rank(scores, n=3)
    assert list(top3["entity_id"]) == ["E_0001", "E_0002", "E_0003"]


def test_rank_is_stable_under_input_reorder() -> None:
    """Shuffling the input DataFrame should not change the ranking output."""
    df = generate_sample(n=150, seed=24)
    scores = score(df)

    a = rank(scores, n=20).reset_index(drop=True)
    b = rank(scores.sample(frac=1.0, random_state=99).reset_index(drop=True), n=20).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_rank_negative_n_raises() -> None:
    scores = pd.DataFrame(
        [{"entity_id": "E_0001", "risk_score": 0.5, "cold_start": False}]
    )
    with pytest.raises(ValueError, match="n must be >= 0"):
        rank(scores, n=-1)


def test_rank_missing_columns_raises() -> None:
    bad = pd.DataFrame([{"entity_id": "E_0001"}])
    with pytest.raises(KeyError, match="missing columns"):
        rank(bad, n=5)


def test_rank_includes_cold_start_flag() -> None:
    """Cold-start entities are not filtered out (caller decides what to do with them)."""
    df = generate_sample(n=300, seed=25)
    scores = score(df)
    top50 = rank(scores, n=50)
    # The frame should preserve the cold_start column.
    assert "cold_start" in top50.columns
