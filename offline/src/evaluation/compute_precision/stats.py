"""Compute precision from MANUAL review sheets for AFFILIATED_WITH, ORG_COAUTHORED_WITH, ACTIVE_IN.

Usage:
    uv run python -m src.evaluation.compute_precision --round 1
    uv run python -m src.evaluation.compute_precision --round 2          # pools round 1 + round 2 for round-2 types
    uv run python -m src.evaluation.compute_precision --round 1 --sheet1 path.csv --overlap path.csv --out-dir dir

Stops with exit code 2 and the offending rows if any label is missing/invalid. Never fills labels itself.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.evaluation.compute_precision.config import FAIL_POINT, PASS_LOWER
from src.evaluation.compute_precision.validation import norm
from src.evaluation.kg_accuracy import WILSON, proportion_ci  # noqa: E402


# ------------------------------------------------------------------------------------------------ statistics
def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson 95% CI from the shared reliable-kg-estimation estimators (exact bounds near 0/n)."""
    return proportion_ci(k, n, alpha=alpha, method=WILSON)


def final_label(r: dict[str, str]) -> str:
    return norm(r.get("adjudicated_label", "")) or norm(r["label"])


def type_stats(rows: list[dict[str, str]]) -> dict[str, Any]:
    labs = Counter(final_label(r) for r in rows)
    c, i, u = labs["correct"], labs["incorrect"], labs["unverifiable"]
    n = c + i + u
    lo_a, hi_a = wilson(c, c + i)
    lo_b, hi_b = wilson(c, n)
    errs = Counter(norm(r["error_type"]) for r in rows if final_label(r) == "incorrect")
    return {"n": n, "correct": c, "incorrect": i, "unverifiable": u,
            "a_exclude_unverifiable": {"n": c + i, "precision": c / (c + i) if c + i else None, "wilson95": [lo_a, hi_a]},
            "b_unverifiable_as_wrong": {"n": n, "precision": c / n if n else None, "wilson95": [lo_b, hi_b]},
            "error_types": dict(errs)}


def decide(st: dict[str, Any], round_no: int) -> tuple[str, str]:
    """Decision uses the conservative variant (b): unverifiable counted as wrong."""
    b = st["b_unverifiable_as_wrong"]
    if not b["n"]:
        return "NO_DATA", "no labelled rows"
    p, lo = b["precision"], b["wilson95"][0]
    if lo >= PASS_LOWER:
        return "PASS", f"Wilson lower bound {lo:.3f} >= {PASS_LOWER}"
    if p < FAIL_POINT:
        return "FAIL", f"sample precision {p:.3f} < {FAIL_POINT}"
    if round_no == 1:
        return "NEEDS_ROUND_2", f"precision {p:.3f} >= {FAIL_POINT} but lower bound {lo:.3f} < {PASS_LOWER}"
    return ("NOT_ESTABLISHED", f"after round 2: sample precision {p:.3f}, Wilson lower bound {lo:.3f} < {PASS_LOWER}; "
            ">=90% cannot be claimed")
