"""Cold-start abuse scorer.

Two-feature percentile-rank score with cold-start (support floor) guard. Anti-leakage
by construction: only consumes pre-event features, never outcome variables.

Public API:
    score(df, *, support_floor=None) -> DataFrame
    rank(scores, n) -> DataFrame
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

# Features the scorer consumes. Anything else in the DataFrame is ignored.
SCORING_FEATURES: tuple[str, ...] = ("excess_ratio", "prior_event_count")

# Features used by the support floor (NOT by the score itself).
SUPPORT_FLOOR_FEATURES: tuple[str, ...] = (
    "total_activity_count",
    "prior_event_count",
    "prior_event_value",
)

# Forbidden feature names. If any appear in input, raise ValueError. Catches
# accidental leakage of outcome variables.
FORBIDDEN_FEATURES: frozenset[str] = frozenset(
    {
        "approved_event_count",
        "approved_event_value",
        "is_resolved",
        "resolution",
        "outcome",
        "label",
        "is_abuse",
        "is_fraud",
    }
)


@dataclass(frozen=True)
class SupportFloor:
    """Cold-start support floor. Below it, scores are flagged low-confidence."""

    min_activity: int = 5
    min_prior_count: int = 3
    # Default min_value computed from data (P80 of nonzero prior_value) at score time.
    min_value: float | None = None

    def passes(self, row: pd.Series, computed_min_value: float) -> bool:
        v = self.min_value if self.min_value is not None else computed_min_value
        if row["total_activity_count"] < self.min_activity:
            return False
        if row["prior_event_count"] >= self.min_prior_count:
            return True
        if row["prior_event_value"] >= v:
            return True
        return False


def score(
    df: pd.DataFrame,
    *,
    support_floor: SupportFloor | None = None,
) -> pd.DataFrame:
    """Score every entity in df.

    Args:
        df: input DataFrame. Must contain expected_event_rate, observed_event_rate,
            prior_event_count, total_activity_count, prior_event_value.
        support_floor: cold-start guard. Defaults to SupportFloor() with min_value
            computed from the data (P80 of nonzero prior_event_value).

    Returns:
        DataFrame with columns: entity_id, risk_score (0..1), cold_start (bool).
        Sorted by entity_id ascending.

    Raises:
        ValueError if df contains any forbidden feature names (anti-leakage check).
        KeyError if df is missing a required input column.
    """
    _check_no_leakage(df.columns)
    _check_required_columns(df.columns)

    if support_floor is None:
        support_floor = SupportFloor()

    # Build scoring features.
    excess_ratio = (df["observed_event_rate"] - df["expected_event_rate"]).clip(lower=0.0)
    prior_count = df["prior_event_count"].astype("float64")

    # Percentile rank in [0, 1]. Ties get the average rank.
    pct_excess = excess_ratio.rank(pct=True, method="average")
    pct_count = prior_count.rank(pct=True, method="average")
    risk_score = ((pct_excess + pct_count) / 2.0).round(6)

    # Compute the data-derived support-floor threshold for prior_event_value.
    nonzero_values = df.loc[df["prior_event_count"] >= 1, "prior_event_value"]
    if len(nonzero_values) > 0:
        computed_min_value = float(nonzero_values.quantile(0.80))
    else:
        computed_min_value = float("inf")

    cold_start = ~df.apply(
        lambda r: support_floor.passes(r, computed_min_value),
        axis=1,
    )

    out = pd.DataFrame(
        {
            "entity_id": df["entity_id"].values,
            "risk_score": risk_score.values,
            "cold_start": cold_start.values,
        }
    )
    return out.sort_values("entity_id", ascending=True, ignore_index=True)


def rank(scores: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Return top-N highest-risk entities, ties broken by entity_id ascending.

    Cold-start entities are still included (transparency), but flagged in the
    cold_start column. Consumers can filter them out if desired.

    Args:
        scores: output of score(). Must contain entity_id, risk_score, cold_start.
        n: number of rows to return (default 20).

    Returns:
        DataFrame of length min(n, len(scores)). Sorted by risk_score desc, then
        entity_id asc.
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    required = {"entity_id", "risk_score", "cold_start"}
    missing = required - set(scores.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")

    sorted_df = scores.sort_values(
        by=["risk_score", "entity_id"],
        ascending=[False, True],
        ignore_index=True,
    )
    return sorted_df.head(n).reset_index(drop=True)


def _check_no_leakage(columns: Iterable[str]) -> None:
    bad = sorted(set(columns) & FORBIDDEN_FEATURES)
    if bad:
        raise ValueError(
            f"input contains forbidden outcome columns: {bad}. "
            "The scorer is no-leakage by design and will not consume post-event variables."
        )


def _check_required_columns(columns: Iterable[str]) -> None:
    required = {
        "entity_id",
        "total_activity_count",
        "prior_event_count",
        "prior_event_value",
        "expected_event_rate",
        "observed_event_rate",
    }
    missing = sorted(required - set(columns))
    if missing:
        raise KeyError(f"input is missing required columns: {missing}")
