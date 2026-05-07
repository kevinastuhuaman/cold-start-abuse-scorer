"""Test the support floor (cold-start guard) behavior."""

from __future__ import annotations

import pandas as pd

from cold_start_abuse_scorer import SupportFloor, score


def _row(
    entity_id: str,
    activity: int,
    count: int,
    value: float,
    expected: float = 0.05,
    observed: float = 0.20,
) -> dict:
    return {
        "entity_id": entity_id,
        "total_activity_count": activity,
        "prior_event_count": count,
        "prior_event_value": value,
        "expected_event_rate": expected,
        "observed_event_rate": observed,
    }


def test_low_activity_is_cold_start() -> None:
    """An entity with <5 activity is ALWAYS cold-start regardless of count/value."""
    df = pd.DataFrame(
        [
            _row("E_0001", activity=1, count=10, value=10000.0),
            _row("E_0002", activity=4, count=20, value=20000.0),
        ]
    )
    out = score(df)
    assert all(out["cold_start"]), "low-activity entities must be flagged cold-start"


def test_high_activity_with_3_events_passes_floor() -> None:
    """activity >= 5 AND count >= 3 should pass the floor (not cold-start)."""
    df = pd.DataFrame(
        [
            _row("E_0010", activity=10, count=3, value=0.0),
        ]
    )
    out = score(df)
    assert not out["cold_start"].iloc[0], "should pass floor via prior_event_count >= 3"


def test_high_activity_with_high_value_passes_floor() -> None:
    """activity >= 5 AND prior_event_value >= P80 should pass the floor.

    Construct a small population where one entity has activity>=5, count<3, but a
    very high prior_event_value relative to the rest.
    """
    rows = [
        _row(f"E_{i:04d}", activity=10, count=2, value=10.0)
        for i in range(20)
    ]
    rows.append(_row("E_9999", activity=10, count=1, value=99999.0))
    df = pd.DataFrame(rows)
    out = score(df)
    target = out[out["entity_id"] == "E_9999"].iloc[0]
    assert not target["cold_start"], "high prior_event_value should pass the floor"


def test_high_activity_low_count_low_value_is_cold_start() -> None:
    """activity >= 5 but count < 3 AND value < P80 → still cold-start.

    Build a mixed population so P80 is genuinely above the low-value entities.
    The low-value entities have count<3 AND value<P80, so they should be cold-start.
    The high-value entities pass via the prior_event_count branch.
    """
    rows: list[dict] = []
    for i in range(15):
        rows.append(_row(f"E_low_{i:02d}", activity=10, count=1, value=5.0))
    for i in range(5):
        rows.append(_row(f"E_hi_{i:02d}", activity=10, count=10, value=10_000.0))
    df = pd.DataFrame(rows)
    out = score(df)
    low_results = out[out["entity_id"].str.startswith("E_low_")]
    assert all(low_results["cold_start"]), "thin-evidence entities should be cold-start"


def test_custom_support_floor_overrides_min_value() -> None:
    """Passing a SupportFloor with explicit min_value bypasses the data-derived P80."""
    df = pd.DataFrame(
        [
            _row("E_low", activity=10, count=1, value=50.0),
            _row("E_hi", activity=10, count=1, value=200.0),
        ]
    )

    floor = SupportFloor(min_activity=5, min_prior_count=3, min_value=100.0)
    out = score(df, support_floor=floor)
    by_id = out.set_index("entity_id")
    assert by_id.loc["E_low", "cold_start"]   # below threshold
    assert not by_id.loc["E_hi", "cold_start"]  # above threshold


def test_custom_min_activity() -> None:
    """A stricter min_activity filters out medium-activity entities."""
    df = pd.DataFrame(
        [
            _row("E_med", activity=8, count=5, value=500.0),
            _row("E_hi", activity=20, count=5, value=500.0),
        ]
    )
    floor = SupportFloor(min_activity=10, min_prior_count=3)
    out = score(df, support_floor=floor)
    by_id = out.set_index("entity_id")
    assert by_id.loc["E_med", "cold_start"]
    assert not by_id.loc["E_hi", "cold_start"]
