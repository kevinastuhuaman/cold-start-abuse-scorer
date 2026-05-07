"""Command-line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .generator import generate_sample
from .scorer import rank, score


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cold-start-abuse-scorer",
        description="Rank risky entities with zero fraud labels. Percentile-based, no-leakage.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    score_p = sub.add_parser("score", help="Score a CSV of entities and print top-N.")
    score_p.add_argument("input", type=Path, help="path to events CSV")
    score_p.add_argument("--top", type=int, default=20, help="rows to print (default 20)")
    score_p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="optional path to write full scored CSV",
    )

    gen_p = sub.add_parser("generate", help="Generate a synthetic events CSV.")
    gen_p.add_argument("output", type=Path, help="path to write CSV")
    gen_p.add_argument("--n", type=int, default=1000, help="entities to generate (default 1000)")
    gen_p.add_argument("--seed", type=int, default=42, help="random seed (default 42)")

    args = parser.parse_args(argv)

    if args.cmd == "score":
        return _cmd_score(args)
    if args.cmd == "generate":
        return _cmd_generate(args)
    parser.print_help()
    return 2


def _cmd_score(args: argparse.Namespace) -> int:
    if not args.input.exists():
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 1
    df = pd.read_csv(args.input)
    scores = score(df)
    top = rank(scores, n=args.top)

    print(f"Top {len(top)} highest-risk entities (cold-start flagged where applicable):\n")
    print(top.to_string(index=False))

    if args.output is not None:
        scores.to_csv(args.output, index=False)
        print(f"\nFull scored output written to: {args.output}")

    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    df = generate_sample(n=args.n, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Generated {len(df)} entities → {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
