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

from src.graph.integrity.context import AuditErrors



def write_error_csvs(out_dir: Path, errors: AuditErrors) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    node_path = out_dir / "node_errors.csv"
    edge_path = out_dir / "edge_errors.csv"
    with node_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["check", "id", "detail"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(errors.node_errors)
    with edge_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["check", "type", "from", "to", "detail"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(errors.edge_errors)
    return node_path, edge_path


def build_report(
    *,
    live_counts: dict[str, int],
    scanned: dict[str, int],
    nodes_by_label: dict[str, int],
    state: dict[str, Any],
    errors: AuditErrors,
    database_label: str,
) -> dict[str, Any]:
    counts_match_live = (
        scanned["nodes"] == live_counts["scoped_nodes"]
        and scanned["edges"] == live_counts["scoped_edges"]
    )
    error_checks: dict[str, int] = {}
    for row in errors.node_errors:
        error_checks[row["check"]] = error_checks.get(row["check"], 0) + 1
    for row in errors.edge_errors:
        error_checks[row["check"]] = error_checks.get(row["check"], 0) + 1
    result = "PASS" if errors.total == 0 and counts_match_live else "FAIL"
    return {
        "audit": "graph_integrity_all",
        "scope_id": SCOPE_ID,
        "database": database_label,
        "finished_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "live_counts": live_counts,
        "scanned": scanned,
        "counts_match_live": counts_match_live,
        "nodes_by_label": nodes_by_label,
        "edges_by_type": state["edge_type_counts"],
        "node_errors": len(errors.node_errors),
        "edge_errors": len(errors.edge_errors),
        "errors_by_check": error_checks,
        "sample_errors": (errors.node_errors[:10] + errors.edge_errors[:10]),
        "result": result,
    }


def iter_batches(items: Iterable[Any], size: int) -> Iterable[list[Any]]:
    batch: list[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


_ = write_json  # re-exported for the CLI; kept imported here for a single dependency surface
_ = log
