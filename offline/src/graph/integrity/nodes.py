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

from src.graph.integrity.context import AuditContext, AuditErrors, DOI_RE, IDENTITY_STATUSES, LABELS, REQUIRED_NODE_FIELDS



def url_ok(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def check_node(node: dict[str, Any], ctx: AuditContext, errors: AuditErrors) -> None:
    """Run all invariants for one live node row {id, labels, props}."""
    node_id = str(node.get("id") or "")
    labels = [l for l in node.get("labels", [])]
    props = node.get("props", {})

    known = [l for l in labels if l in LABELS]
    if len(known) != 1:
        errors.add_node("label_whitelist", node_id, f"expected exactly one known label, got {labels}")
        return
    label = known[0]

    if not node_id:
        errors.add_node("id_missing", node_id, "empty id")
        return
    if ctx.node_label_of.get(node_id) != label:
        errors.add_node(
            "snapshot_mismatch", node_id,
            f"live label {label} not in snapshot as ({label}, {node_id})",
        )

    if props.get("scope_id") != SCOPE_ID:
        errors.add_node("scope_id", node_id, f"scope_id={props.get('scope_id')!r}")

    for field_name in REQUIRED_NODE_FIELDS[label]:
        value = props.get(field_name)
        if value is None or value == "" or value == []:
            errors.add_node("required_field", node_id, f"{label}.{field_name} missing")

    if label == "Paper":
        year = props.get("year")
        if not isinstance(year, int):
            errors.add_node("year_type", node_id, f"year={year!r} is not an int")
        else:
            lo, hi = ctx.scope_years
            if not (lo <= year <= hi):
                errors.add_node("year_out_of_scope", node_id, f"year {year} outside [{lo},{hi}]")

    if label == "Author":
        status = props.get("identity_status")
        if status is not None and status not in IDENTITY_STATUSES:
            errors.add_node("identity_status", node_id, f"unknown identity_status {status!r}")

    doi = props.get("doi")
    if doi and not DOI_RE.match(str(doi)):
        errors.add_node("doi_syntax", node_id, f"doi={doi!r}")

    source_url = props.get("source_url")
    if source_url and not url_ok(str(source_url)):
        errors.add_node("source_url_syntax", node_id, f"source_url={source_url!r}")
