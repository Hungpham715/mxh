"""Full-graph integrity audit (gate G2): 100% of in-scope nodes and edges, no sampling.

Pure check functions live here so they can be unit-tested without a database; the CLI
`scripts/graph_integrity_audit.py` fetches live rows and calls them.

Checks performed on EVERY in-scope node/edge:
- label/type whitelist, exactly one owning label per node
- unique ids, scope_id present and equal to the project scope
- endpoint existence and endpoint labels per REL_SCHEMA
- duplicate (type, from, to) edges, self-loops
- canonical direction for symmetric types (COAUTHORED_WITH, ORG_COAUTHORED_WITH: from < to)
- evidence_paper_ids all reference in-scope Papers; evidence_count == len(evidence_paper_ids)
- year sanity (first_year <= last_year; Paper.year within the declared scope window)
- DOI / source_url syntax
- FIRST_AUTHOR_OF position == 1 and exactly one per paper; OTHER_AUTHOR_OF position > 1
- APPEARS_IN matches papers.venue_id and at most one per paper
- AFFILIATED_WITH supported by actual authorship on every evidence paper
- HAS_TOPIC present in paper_topics with a non-empty evidence_span
- CITES pair present in citations.jsonl; no self-citation
- RESEARCHES / ACTIVE_IN evidence_count >= MIN_TOPIC_PAPERS
- DB (label,id) node set and (type,from,to) edge set EQUAL the deterministic snapshot
  (processed JSONL + derive_edges), in both directions (missing / extra)
"""
from __future__ import annotations

import csv
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from src.common import SCOPE_ID, log, write_json
from src.graph.derive import MIN_TOPIC_PAPERS, REL_SCHEMA, REL_TYPES, derive_edges, topic_nodes

from src.graph.integrity.context import (
    AuditContext,
    AuditErrors,
    DOI_RE,
    IDENTITY_STATUSES,
    LABELS,
    REQUIRED_NODE_FIELDS,
    SYMMETRIC_TYPES,
    build_context,
)
from src.graph.integrity.nodes import (
    check_node,
    url_ok,
)
from src.graph.integrity.edges import (
    check_edge,
    check_snapshot_node_coverage,
    finalize_edge_checks,
    new_edge_state,
)
from src.graph.integrity.reporting import (
    _,
    build_report,
    iter_batches,
    write_error_csvs,
)

__all__ = [
    'Any',
    'AuditContext',
    'AuditErrors',
    'DOI_RE',
    'IDENTITY_STATUSES',
    'Iterable',
    'LABELS',
    'MIN_TOPIC_PAPERS',
    'Path',
    'REL_SCHEMA',
    'REL_TYPES',
    'REQUIRED_NODE_FIELDS',
    'SCOPE_ID',
    'SYMMETRIC_TYPES',
    'annotations',
    'build_context',
    'build_report',
    'check_edge',
    'check_node',
    'check_snapshot_node_coverage',
    'csv',
    'dataclass',
    'derive_edges',
    'field',
    'finalize_edge_checks',
    'iter_batches',
    'log',
    'new_edge_state',
    're',
    'time',
    'topic_nodes',
    'url_ok',
    'urlparse',
    'write_error_csvs',
    'write_json',
]
