"""Compute precision from MANUAL review sheets for AFFILIATED_WITH, ORG_COAUTHORED_WITH, ACTIVE_IN.

Usage:
    uv run python -m src.evaluation.compute_precision --round 1
    uv run python -m src.evaluation.compute_precision --round 2          # pools round 1 + round 2 for round-2 types
    uv run python -m src.evaluation.compute_precision --round 1 --sheet1 path.csv --out-dir dir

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

from src.evaluation.compute_precision.config import EVAL
from src.evaluation.compute_precision.reporting import run
from src.evaluation.kg_accuracy import WILSON, proportion_ci  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, choices=(1, 2), default=1)
    ap.add_argument("--sheet1", type=Path, default=EVAL / "review_sheet_round1.csv")
    ap.add_argument("--sheet2", type=Path, default=EVAL / "review_sheet_round2.csv")
    ap.add_argument("--prebuilt2", type=Path, default=EVAL / "sampling" / "round2_prebuilt_DO_NOT_REVIEW.csv")
    ap.add_argument("--round2-out", type=Path, default=EVAL / "review_sheet_round2.csv")
    ap.add_argument("--out-dir", type=Path, default=EVAL / "manual_results")
    a = ap.parse_args(argv)
    return run(a.round, a.sheet1, a.sheet2, a.out_dir, a.prebuilt2, a.round2_out)
