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

from src.evaluation.compute_precision.config import (
    ERROR_TYPES,
    EVAL,
    FAIL_POINT,
    LABELS,
    PASS_LOWER,
    SUGGESTIONS,
    TYPES,
)
from src.evaluation.compute_precision.entry import (
    main,
)
from src.evaluation.compute_precision.reporting import (
    fmt,
    make_round2_sheet,
    run,
    to_markdown,
)
from src.evaluation.compute_precision.stats import (
    decide,
    final_label,
    type_stats,
    wilson,
)
from src.evaluation.compute_precision.validation import (
    LabelError,
    norm,
    read_sheet,
    validate,
)
from src.evaluation.kg_accuracy import WILSON, proportion_ci  # noqa: E402

__all__ = [
    'Any',
    'Counter',
    'ERROR_TYPES',
    'EVAL',
    'FAIL_POINT',
    'LABELS',
    'LabelError',
    'PASS_LOWER',
    'Path',
    'SUGGESTIONS',
    'TYPES',
    'WILSON',
    'annotations',
    'argparse',
    'csv',
    'decide',
    'defaultdict',
    'final_label',
    'fmt',
    'json',
    'main',
    'make_round2_sheet',
    'math',
    'norm',
    'proportion_ci',
    'read_sheet',
    'run',
    'sys',
    'to_markdown',
    'type_stats',
    'validate',
    'wilson',
]
