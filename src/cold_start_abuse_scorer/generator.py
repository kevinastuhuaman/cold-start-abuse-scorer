"""Synthetic dataset generator for the cold-start scoring problem.

Generates a deterministic-by-seed DataFrame of N entities with realistic mix of
normal users, noisy normals, moderate abusers, and heavy abusers. See
SYNTHETIC_DATA_SPEC.md (kept private to the dev process) for the design rationale.

All randomness flows through `numpy.random.default_rng(seed)`. No `random.random`,
no `time.time()`, no environment-derived entropy. The same seed always produces
the same DataFrame on the same library versions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEGMENT_NORMAL = "normal"
SEGMENT_NOISY = "noisy"
SEGMENT_MODERATE = "moderate"
SEGMENT_HEAVY = "heavy"

# Default population mix. 70 / 20 / 8 / 2.
DEFAULT_MIX: dict[str, float] = {
    SEGMENT_NORMAL: 0.70,
    SEGMENT_NOISY: 0.20,
    SEGMENT_MODERATE: 0.08,
    SEGMENT_HEAVY: 0.02,
}

# Segment-specific excess (observed - expected) ratio offsets. Bounded so
# observed_event_rate stays in [0, 1] after clipping.
SEGMENT_EXCESS: dict[str, tuple[float, float]] = {
    # (mean offset above expected, std)
    SEGMENT_NORMAL: (0.00, 0.01),
    SEGMENT_NOISY: (0.04, 0.02),
    SEGMENT_MODERATE: (0.18, 0.05),
    SEGMENT_HEAVY: (0.45, 0.10),
}

# Segment-specific event-count multipliers vs activity.
SEGMENT_COUNT_MULT: dict[str, float] = {
    SEGMENT_NORMAL: 0.05,
    SEGMENT_NOISY: 0.12,
    SEGMENT_MODERATE: 0.32,
    SEGMENT_HEAVY: 0.55,
}

# Segment-specific log-normal mean for per-event value (USD-equivalent units).
SEGMENT_VALUE_MU: dict[str, float] = {
    SEGMENT_NORMAL: 2.8,   # exp(2.8) ≈ $16
    SEGMENT_NOISY: 3.1,    # exp(3.1) ≈ $22
    SEGMENT_MODERATE: 3.7, # exp(3.7) ≈ $40
    SEGMENT_HEAVY: 4.4,    # exp(4.4) ≈ $81
}


def generate_sample(
    n: int = 1000,
    seed: int = 42,
    mix: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Generate a synthetic events DataFrame.

    Args:
        n: number of entities to generate (default 1000).
        seed: random seed (default 42). Same seed → same DataFrame.
        mix: segment proportions. Defaults to 70/20/8/2 normal/noisy/moderate/heavy.

    Returns:
        pandas.DataFrame with these columns, sorted by entity_id ascending:
            entity_id, total_activity_count, prior_event_count,
            prior_event_value, expected_event_rate, observed_event_rate.
    """
    if mix is None:
        mix = DEFAULT_MIX
    if abs(sum(mix.values()) - 1.0) > 1e-6:
        raise ValueError(f"mix must sum to 1.0, got {sum(mix.values())}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")

    rng = np.random.default_rng(seed)

    # Assign segments deterministically by index after a deterministic shuffle.
    segments = _assign_segments(n, mix, rng)

    # Per-entity baselines.
    activity = rng.poisson(lam=8.0, size=n).clip(1, 50).astype(np.int64)
    expected_rate = rng.beta(a=2.0, b=30.0, size=n).clip(0.0, 1.0)

    # Per-entity excess offset → observed_rate.
    excess = np.zeros(n, dtype=np.float64)
    count_mult = np.zeros(n, dtype=np.float64)
    value_mu = np.zeros(n, dtype=np.float64)
    for seg, (mean_offset, std) in SEGMENT_EXCESS.items():
        idx = segments == seg
        excess[idx] = rng.normal(mean_offset, std, size=int(idx.sum())).clip(0.0, None)
        count_mult[idx] = SEGMENT_COUNT_MULT[seg]
        value_mu[idx] = SEGMENT_VALUE_MU[seg]
    observed_rate = (expected_rate + excess).clip(0.0, 1.0)

    # Prior event count: poisson around (activity * count_mult).
    expected_count = activity.astype(np.float64) * count_mult
    prior_count = rng.poisson(lam=expected_count.clip(1e-6, None)).astype(np.int64)
    # An entity with zero activity history can still have zero events; clip negatives just in case.
    prior_count = prior_count.clip(0, None)

    # Prior event value: log-normal per event, summed.
    # If prior_count == 0, value is 0.
    prior_value = np.zeros(n, dtype=np.float64)
    nonzero = prior_count > 0
    if nonzero.any():
        # Log-normal: exp(N(mu, sigma)). Per-event values, multiplied by count.
        per_event = rng.lognormal(mean=value_mu[nonzero], sigma=0.6)
        prior_value[nonzero] = (per_event * prior_count[nonzero]).round(2)

    df = pd.DataFrame(
        {
            "entity_id": [f"E_{i + 1:04d}" for i in range(n)],
            "total_activity_count": activity,
            "prior_event_count": prior_count,
            "prior_event_value": prior_value,
            "expected_event_rate": expected_rate.round(6),
            "observed_event_rate": observed_rate.round(6),
        }
    )
    return df.sort_values("entity_id", ascending=True, ignore_index=True)


def _assign_segments(
    n: int,
    mix: dict[str, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Assign each of n entities a segment label deterministically.

    Strategy: build the full label vector by counts, then shuffle with rng.
    """
    counts = {seg: int(round(p * n)) for seg, p in mix.items()}
    # Adjust for rounding so total == n.
    diff = n - sum(counts.values())
    largest_seg = max(counts, key=lambda s: counts[s])
    counts[largest_seg] += diff

    labels: list[str] = []
    for seg, c in counts.items():
        labels.extend([seg] * c)

    arr = np.array(labels, dtype=object)
    rng.shuffle(arr)
    return arr
