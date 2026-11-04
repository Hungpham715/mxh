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


LABELS = ("Author", "Paper", "Institution", "Venue", "Topic")
SYMMETRIC_TYPES = {"COAUTHORED_WITH", "ORG_COAUTHORED_WITH"}
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
IDENTITY_STATUSES = {"verified", "source_only", "unresolved"}

REQUIRED_NODE_FIELDS = {
    "Author": ("name",),
    "Paper": ("title", "year"),
    "Institution": ("name",),
    "Venue": ("name",),
    "Topic": ("name", "topic_key"),
}


@dataclass
class AuditContext:
    """Snapshot-derived reference data used to check every live row."""

    node_label_of: dict[str, str]                      # id -> label (ids unique across labels)
    snapshot_node_keys: set[tuple[str, str]]           # (label, id)
    derived_edge_keys: set[tuple[str, str, str]]       # (type, from, to)
    paper_years: dict[str, int]
    paper_venue: dict[str, str]                        # paper_id -> venue_id
    authorship: set[tuple[str, str]]                   # (author_id, paper_id)
    paper_topics: dict[tuple[str, str], dict[str, Any]]  # (paper_id, topic_id) -> row
    citations: set[tuple[str, str]]                    # (citing, cited)
    scope_years: tuple[int, int] = (1900, 2100)

    @property
    def paper_ids(self) -> set[str]:
        return {i for i, l in self.node_label_of.items() if l == "Paper"}


@dataclass
class AuditErrors:
    node_errors: list[dict[str, Any]] = field(default_factory=list)
    edge_errors: list[dict[str, Any]] = field(default_factory=list)

    def add_node(self, check: str, node_id: str, detail: str) -> None:
        self.node_errors.append({"check": check, "id": node_id, "detail": detail})

    def add_edge(self, check: str, rel_type: str, src: str, dst: str, detail: str) -> None:
        self.edge_errors.append(
            {"check": check, "type": rel_type, "from": src, "to": dst, "detail": detail}
        )

    @property
    def total(self) -> int:
        return len(self.node_errors) + len(self.edge_errors)


def build_context(rows: dict[str, list[dict[str, Any]]], scope_years: tuple[int, int]) -> AuditContext:
    """Build the reference context from validated processed tables (same inputs as the importer)."""
    node_label_of: dict[str, str] = {}
    snapshot_node_keys: set[tuple[str, str]] = set()
    table_label = {
        "papers.jsonl": "Paper",
        "authors.jsonl": "Author",
        "institutions.jsonl": "Institution",
        "venues.jsonl": "Venue",
    }
    for table, label in table_label.items():
        for row in rows[table]:
            node_label_of[row["id"]] = label
            snapshot_node_keys.add((label, row["id"]))
    for topic in topic_nodes("topics-v1.0"):
        node_label_of[topic["id"]] = "Topic"
        snapshot_node_keys.add(("Topic", topic["id"]))

    # Integrity audits are read-only diagnostics; deriving expected edge keys must not rewrite
    # the pipeline's rejection artifacts as a side effect.
    edges = derive_edges(rows, write_rejections=False)
    derived_edge_keys = {
        (rtype, edge["from"], edge["to"]) for rtype in REL_TYPES for edge in edges[rtype]
    }

    authorship = {(r["author_id"], r["paper_id"]) for r in rows["paper_authors.jsonl"]}
    paper_topics = {
        (r["paper_id"], r["topic_id"]): r for r in rows["paper_topics.jsonl"]
    }
    citations = {(r["citing_paper_id"], r["cited_paper_id"]) for r in rows["citations.jsonl"]}
    return AuditContext(
        node_label_of=node_label_of,
        snapshot_node_keys=snapshot_node_keys,
        derived_edge_keys=derived_edge_keys,
        paper_years={p["id"]: p["year"] for p in rows["papers.jsonl"]},
        paper_venue={p["id"]: p["venue_id"] for p in rows["papers.jsonl"]},
        authorship=authorship,
        paper_topics=paper_topics,
        citations=citations,
        scope_years=scope_years,
    )
