# cold-start-abuse-scorer 🎯 · Rank risky entities with zero fraud labels.

<p align="center">
  <img src="assets/hero.png" alt="cold-start-abuse-scorer hero" width="1100">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest">
  <img src="https://img.shields.io/badge/MIT-License-FEE413?style=for-the-badge" alt="MIT">
</p>

Most open-source fraud tooling assumes you already have a labeled training set. Most marketplace, fintech, and community-platform trust teams don't, at least not at launch, in a new region, or for a new feature. This package solves the cold-start regime: rank risky entities using only pre-event behavioral features (excess event rate, prior event count) plus a support floor that flags low-evidence entities instead of pretending to score them.

## What it does

- Score every entity on a 0-to-1 scale using two percentile-ranked features: excess event rate (observed minus expected) and prior event count.
- Flag low-evidence entities as `cold_start=True` so reviewers know which scores are confident and which are noise.
- Reject any post-event outcome variable as input. The scorer raises a `ValueError` if you accidentally pass `is_fraud`, `outcome`, `resolution`, etc. Leakage fails loudly, not silently.
- Generate deterministic-by-seed synthetic data so demos, tests, and tutorials all reproduce byte-identically.
- Ship a CLI (`cold-start-abuse-scorer score events.csv --top 20`) plus a 3-function Python API (`generate_sample`, `score`, `rank`).

## How it works

```
input CSV / DataFrame
        │
        ▼
┌──────────────────────────────────────────────┐
│ 1. anti-leakage check                        │
│    reject any forbidden outcome columns      │
└──────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────┐
│ 2. feature build                             │
│    excess_ratio = max(observed - expected, 0)│
│    prior_count  = prior_event_count          │
└──────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────┐
│ 3. percentile rank each feature              │
│    risk_score = mean of the two ranks        │
└──────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────┐
│ 4. support floor (cold-start guard)          │
│    activity >= 5 AND (count >= 3 OR          │
│    value >= P80) → confident                 │
│    else → cold_start = True                  │
└──────────────────────────────────────────────┘
        │
        ▼
   ranked output
```

```python
from cold_start_abuse_scorer import generate_sample, score, rank

df = generate_sample(n=1000, seed=42)
scores = score(df)
top20 = rank(scores, n=20)
print(top20)
```

```bash
cold-start-abuse-scorer generate events.csv --n 1000
cold-start-abuse-scorer score events.csv --top 20
```

## Tech stack

- **Language:** Python 3.10+ with strict type hints and a typed package marker (`py.typed`).
- **Numerics:** pandas + NumPy for vectorized percentile ranking and deterministic random sampling via `np.random.default_rng`.
- **CLI:** argparse with two subcommands (`generate`, `score`) and a setuptools entry point.
- **Tests:** pytest with 6 test files covering anti-leakage, determinism (frozen hash), support floors, monotonicity, ranking stability, and a repository-wide scrub scan.
- **CI:** GitHub Actions matrix on Python 3.10/3.11/3.12, runs lint + tests + a CLI smoke test on every push.

## What I learned

- Cold-start scoring is mostly a question of what you refuse to do. The interesting problem isn't picking a model. It's deciding when to abstain. The support floor (refuse to confidently rank entities with too little evidence) does more for trust-team adoption than any extra feature would, because reviewers can route low-confidence cases to manual review rather than trust a fragile auto-decision.
- Anti-leakage has to be enforced in code, not just policy. Any team will eventually try to "improve" a scorer by feeding it the variable they're predicting. Raising `ValueError` on a fixed list of outcome column names catches it at the API boundary, before the scorer can produce numbers that look good in evaluation and useless in deployment.
- Determinism is the cheapest credibility win in MBA-grade analytics tooling. Freezing a SHA-256 hash of the default sample DataFrame turned every demo, tutorial, and test into a contract: when something breaks (library bump, refactor, accidental seed change) the hash fails first and explains itself, instead of leaving the reader to wonder whether their environment is wrong.
