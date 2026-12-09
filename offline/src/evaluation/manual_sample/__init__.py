"""Two-round stratified sample for MANUAL review of AFFILIATED_WITH, ORG_COAUTHORED_WITH, ACTIVE_IN.

* Reads the 3 relationship types from Neo4j AuraDB with a READ-ONLY session (default_access_mode=READ,
  execute_read). Nothing is written to the database.
* Cross-checks the AuraDB edge set against the local snapshot (data/processed + derived edges); aborts on mismatch.
* Stratifies by institution-frequency tier x source-confidence (whether an ACL-printed affiliation backs the edge),
  proportional allocation, fixed seed. Round 1 = 50 per type; round 2 = 50 more per type, disjoint, reserved in
  evaluation/sampling/ and NOT placed in any reviewer sheet.
* Reviewer sheets contain only source metadata (titles, links, author positions, affiliation strings as printed in
  the source metadata). No automated labels, no confidence/stratum fields.

Run:  uv run python -m src.evaluation.manual_sample
"""
from __future__ import annotations

import csv
import hashlib
import random
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.common import EVAL, PROCESSED, RAW, ROOT, SCOPE_ID, load_env, log, read_json, read_jsonl, setup_logging, write_json
from src.data.contracts import load_dataset
from src.data.normalize import short_oa
from src.graph.derive import derive_edges

from src.evaluation.manual_sample.config import (
    LABEL_COLUMNS,
    OVERLAP_PER_TYPE,
    PER_ROUND,
    SAMPLING,
    SEED,
    SHEET_COLUMNS,
    TOPIC_VI,
    TYPES,
    read_edges_from_aura,
)
from src.evaluation.manual_sample.context import (
    Context,
)
from src.evaluation.manual_sample.sampling import (
    _tier,
    _tier_thresholds,
    allocate,
    stratify,
    two_round_sample,
)
from src.evaluation.manual_sample.rows import (
    build_rows,
    entity_name,
    evidence,
    supporting,
    write_plain,
    write_sheet,
)
from src.evaluation.manual_sample.entry import (
    _strata_for,
    git_state,
    main,
)

__all__ = [
    'Any',
    'Context',
    'Counter',
    'EVAL',
    'LABEL_COLUMNS',
    'OVERLAP_PER_TYPE',
    'PER_ROUND',
    'PROCESSED',
    'Path',
    'RAW',
    'ROOT',
    'SAMPLING',
    'SCOPE_ID',
    'SEED',
    'SHEET_COLUMNS',
    'TOPIC_VI',
    'TYPES',
    'allocate',
    'annotations',
    'build_rows',
    'csv',
    'defaultdict',
    'derive_edges',
    'entity_name',
    'evidence',
    'git_state',
    'hashlib',
    'load_dataset',
    'load_env',
    'log',
    'main',
    'random',
    'read_edges_from_aura',
    'read_json',
    'read_jsonl',
    'setup_logging',
    'short_oa',
    'stratify',
    'subprocess',
    'supporting',
    'time',
    'two_round_sample',
    'write_json',
    'write_plain',
    'write_sheet',
]
