"""Test that generate_sample is deterministic by seed.

Hash is frozen against pandas/numpy versions installed at first capture. If a
library bump changes the hash (ordering, float repr), update the hash and document
which versions produced each value.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from cold_start_abuse_scorer import generate_sample

# Captured on Python 3.14, pandas 3.0.2, numpy 2.4.4.
# If you bump pandas/numpy and this fails, regenerate with:
#   python -c "import hashlib; from cold_start_abuse_scorer import generate_sample; print(hashlib.sha256(generate_sample(1000, 42).to_csv(index=False).encode()).hexdigest())"
DETERMINISM_HASH_N1000_SEED42 = (
    "a2d84f65d815c06b4fe5026cf30f0bb9c316681a4e28e99eb4a0715362c64779"
)


def _hash_df(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()


def test_same_seed_same_output() -> None:
    """Calling generate_sample twice with the same seed gives the same DataFrame."""
    a = generate_sample(n=1000, seed=42)
    b = generate_sample(n=1000, seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_different_output() -> None:
    """Different seeds give different DataFrames."""
    a = generate_sample(n=500, seed=1)
    b = generate_sample(n=500, seed=2)
    assert not a.equals(b)


def test_frozen_hash_n1000_seed42() -> None:
    """The default sample (n=1000, seed=42) should produce a frozen, byte-identical CSV."""
    df = generate_sample(n=1000, seed=42)
    actual = _hash_df(df)
    assert actual == DETERMINISM_HASH_N1000_SEED42, (
        f"determinism hash drifted. Expected {DETERMINISM_HASH_N1000_SEED42}, got {actual}. "
        "If this is intentional (library bump, generator change), update the constant."
    )


def test_shape_and_columns() -> None:
    """The output schema is part of the contract."""
    df = generate_sample(n=100, seed=42)
    assert df.shape == (100, 6)
    assert list(df.columns) == [
        "entity_id",
        "total_activity_count",
        "prior_event_count",
        "prior_event_value",
        "expected_event_rate",
        "observed_event_rate",
    ]


def test_entity_ids_unique_and_sorted() -> None:
    df = generate_sample(n=500, seed=7)
    assert df["entity_id"].is_unique
    assert list(df["entity_id"]) == sorted(df["entity_id"])
