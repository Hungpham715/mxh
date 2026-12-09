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

from src.evaluation.kg_accuracy import WILSON, proportion_ci  # noqa: E402

from src.evaluation.compute_precision.config import ERROR_TYPES, LABELS, TYPES



# ------------------------------------------------------------------------------------------------ io
class LabelError(Exception):
    def __init__(self, problems: list[str]):
        super().__init__(f"{len(problems)} problem(s)")
        self.problems = problems


def read_sheet(path: Path) -> list[dict[str, str]]:
    raw = path.read_bytes().decode("utf-8-sig")
    first = raw.splitlines()[0] if raw else ""
    delim = ";" if first.count(";") > first.count(",") else ","
    rows = list(csv.DictReader(raw.splitlines(keepends=True), delimiter=delim))
    for r in rows:
        for k in list(r):
            r[k] = (r[k] or "").strip()
    return rows


def norm(v: str) -> str:
    return (v or "").strip().lower()


def validate(rows: list[dict[str, str]], name: str, require_adjudication: bool = False) -> list[str]:
    probs = []
    need = {"review_id", "edge_type", "label", "error_type", "reviewer", "note"}
    if rows and need - set(rows[0]):
        return [f"{name}: missing columns {sorted(need - set(rows[0]))}"]
    for i, r in enumerate(rows, start=2):           # line 1 is the header
        rid = r.get("review_id") or f"line {i}"
        lab, et = norm(r["label"]), norm(r["error_type"])
        where = f"{name} line {i} ({rid})"
        if r["edge_type"] not in TYPES:
            probs.append(f"{where}: unknown edge_type {r['edge_type']!r}")
        if not lab:
            probs.append(f"{where}: label is empty")
        elif lab not in LABELS:
            probs.append(f"{where}: invalid label {r['label']!r} (allowed: {', '.join(LABELS)})")
        if not r["reviewer"]:
            probs.append(f"{where}: reviewer is empty")
        if lab == "incorrect" and et not in ERROR_TYPES:
            probs.append(f"{where}: label=incorrect needs error_type in {ERROR_TYPES} (got {r['error_type']!r})")
        if lab in ("correct", "unverifiable") and et:
            probs.append(f"{where}: error_type must be empty when label={lab}")
        if lab == "unverifiable" and not r["note"]:
            probs.append(f"{where}: label=unverifiable requires a note")
        adj = norm(r.get("adjudicated_label", ""))
        if adj and adj not in LABELS:
            probs.append(f"{where}: invalid adjudicated_label {r['adjudicated_label']!r}")
    ids = [r.get("review_id") for r in rows]
    for k, n in Counter(ids).items():
        if n > 1:
            probs.append(f"{name}: duplicate review_id {k}")
    return probs
