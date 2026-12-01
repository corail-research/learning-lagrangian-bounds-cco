"""
txt_format.py — Constants and utilities shared by writers.py / readers.py.

`epsilon` is stored as an exact integer fraction (`epsilon_num`/`epsilon_den`), never
as a float, to avoid any rounding ambiguity between writing and reading
(the solver derives `ceil((eps_den - eps_num) * N / eps_den)`).
"""

from __future__ import annotations

import math
import subprocess
from fractions import Fraction

GENERATOR_VERSION = "0.1.0"


def epsilon_to_fraction(epsilon: float, max_denominator: int = 1000) -> tuple[int, int]:
    """Converts a float epsilon (e.g. 0.1) into a reduced integer fraction (1, 10)."""
    if not (0.0 < epsilon < 1.0):
        raise ValueError(f"epsilon doit être dans (0, 1), reçu {epsilon}")
    frac = Fraction(epsilon).limit_denominator(max_denominator)
    return frac.numerator, frac.denominator


def saa_threshold(epsilon_num: int, epsilon_den: int, N: int) -> int:
    """`ceil((1 - epsilon) * N)` computed exactly in integers."""
    return math.ceil((epsilon_den - epsilon_num) * N / epsilon_den)


def get_git_commit() -> str:
    """Short hash of the current commit, for `meta.txt`. "unknown" if unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"
