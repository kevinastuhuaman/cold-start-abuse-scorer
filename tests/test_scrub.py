"""Repository-wide scrub scan.

Asserts that no Whatnot-specific or domain-leaking strings appear anywhere in the
repo (excluding the .git directory and this test file's own pattern list). Runs
in CI as a gate before any push.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

# Substrings that must NOT appear anywhere in the repo (case-insensitive).
# This list deliberately stays in code so CI catches any future regressions.
FORBIDDEN_PATTERNS: list[str] = [
    r"whatnot",
    r"\bmeg\b",
    r"\bfoley\b",
    r"\bashby\b",
    r"commerce\s*s\&o",
    r"whatnot_refund",
    r"22413",
    r"11697",
    r"10716",
    r"\b2697\b",
    r"\bb_a_\d",  # Whatnot-style entity IDs (B_A_001, etc.)
    r"refund-policy\.kevinastuhuaman",
]

# Files / directories to skip during the scan.
SKIP_DIRS: set[str] = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
    ".eggs",
}
SKIP_FILES: set[str] = {
    # This very file legitimately contains the patterns as tests.
    "test_scrub.py",
    # Lock files contain hashes that may incidentally match.
    "package-lock.json",
}


def _repo_root() -> Path:
    # tests/ is one level under repo root.
    return Path(__file__).resolve().parent.parent


def _iter_text_files(root: Path):
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.name in SKIP_FILES:
            continue
        # Skip binary files by extension.
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".pyc"}:
            continue
        yield path


@pytest.mark.parametrize("pattern", FORBIDDEN_PATTERNS)
def test_no_forbidden_strings(pattern: str) -> None:
    """No file in the repo (excluding skips) should contain `pattern`."""
    regex = re.compile(pattern, re.IGNORECASE)
    root = _repo_root()
    matches: list[tuple[Path, int, str]] = []

    for path in _iter_text_files(root):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, PermissionError):
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                matches.append((path.relative_to(root), lineno, line.strip()[:120]))

    if matches:
        report = "\n".join(f"  {p}:{ln}: {snippet}" for p, ln, snippet in matches[:20])
        pytest.fail(
            f"Forbidden pattern {pattern!r} found in {len(matches)} location(s):\n{report}"
        )
