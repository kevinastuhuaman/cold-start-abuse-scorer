"""cold-start-abuse-scorer. Rank risky entities with zero fraud labels.

Public API:
    generate_sample(n, seed) -> DataFrame   synthetic dataset for demos and tests
    score(df) -> DataFrame                  per-entity risk score in [0, 1] + cold_start flag
    rank(scores, n) -> DataFrame            top-N highest-risk entities

The scorer is anti-leakage by construction: it consumes only pre-event features
(observed/expected event rate, prior event count, total activity, prior event value)
and explicitly rejects post-event outcome variables.

See README.md for narrative + worked example.
"""

from .generator import generate_sample
from .scorer import SupportFloor, rank, score

__all__ = ["generate_sample", "score", "rank", "SupportFloor"]
__version__ = "0.1.0"
