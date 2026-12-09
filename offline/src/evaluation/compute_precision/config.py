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

from src.common import EVAL
from src.evaluation.kg_accuracy import WILSON, proportion_ci


TYPES = ("AFFILIATED_WITH", "ORG_COAUTHORED_WITH", "ACTIVE_IN")
LABELS = ("correct", "incorrect", "unverifiable")
ERROR_TYPES = ("wrong_org", "wrong_author", "entity_merge_error", "evidence_mismatch", "other")
PASS_LOWER = 0.90
FAIL_POINT = 0.85

SUGGESTIONS = {
    "wrong_org": "OpenAlex institution assignment: require agreement with the ACL-printed / PDF affiliation, drop "
                 "OpenAlex-only affiliations or extract affiliations from the PDF header (e.g. GROBID).",
    "wrong_author": "Author alignment by position: add stricter name matching, re-check papers whose source and "
                    "OpenAlex author lists differ, keep mismatches as source_only.",
    "entity_merge_error": "Institution/author entity resolution: map OpenAlex child/parent institutions via ROR "
                          "relationships; do not merge same-name authors; review institution lineage.",
    "evidence_mismatch": "Derivation rule: ORG_COAUTHORED_WITH must require two different authors per institution; "
                         "ACTIVE_IN must recount papers after topic/affiliation fixes; revisit the topic rules.",
    "other": "Read the reviewer notes for this type and classify the failure before changing the pipeline.",
}
