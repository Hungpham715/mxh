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


TYPES = ("AFFILIATED_WITH", "ORG_COAUTHORED_WITH", "ACTIVE_IN")
SEED = 20261107
PER_ROUND = 50
OVERLAP_PER_TYPE = 10
SAMPLING = EVAL / "sampling"

SHEET_COLUMNS = [
    "review_id", "round", "is_overlap", "edge_type", "source_id", "source_name", "target_id", "target_name",
    "paper_id", "paper_title", "paper_url", "pdf_url", "year", "n_supporting_papers", "supporting_papers",
    "evidence_text", "label", "error_type", "reviewer", "note", "adjudicated_label",
]
LABEL_COLUMNS = ("label", "error_type", "reviewer", "note", "adjudicated_label")

TOPIC_VI = {"llm": "Large language models", "mt": "Machine translation", "qa": "Question answering",
            "retrieval": "Retrieval / RAG", "summarization": "Summarization", "safety_eval": "Safety & LLM evaluation"}


# --------------------------------------------------------------------------------------------- AuraDB (READ only)
def read_edges_from_aura() -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    from neo4j import READ_ACCESS

    from src.graph.load import LABELS, connect, database
    from src.graph.derive import REL_TYPES

    drv = connect()
    try:
        with drv.session(database=database(), default_access_mode=READ_ACCESS) as s:
            def q(tx, cypher, **p):
                return [r.data() for r in tx.run(cypher, **p)]

            edges: dict[str, list[dict[str, Any]]] = {}
            for t in TYPES:  # t comes from the fixed whitelist above, never from input
                edges[t] = s.execute_read(q, f"MATCH (a)-[r:{t}]->(b) WHERE r.scope_id = $s "
                                             "RETURN a.id AS src, b.id AS dst, r.evidence_paper_ids AS pids", s=SCOPE_ID)
            counts = {"nodes_by_label": {}, "relationships_by_type": {}}
            for lbl in LABELS:
                counts["nodes_by_label"][lbl] = s.execute_read(
                    q, f"MATCH (n:{lbl}) WHERE n.scope_id = $s RETURN count(n) AS c", s=SCOPE_ID)[0]["c"]
            for t in REL_TYPES:
                counts["relationships_by_type"][t] = s.execute_read(
                    q, f"MATCH ()-[r:{t}]->() WHERE r.scope_id = $s RETURN count(r) AS c", s=SCOPE_ID)[0]["c"]
            counts["server"] = drv.get_server_info().agent
            counts["access_mode"] = "READ (default_access_mode=READ_ACCESS, execute_read)"
    finally:
        drv.close()
    counts["total_nodes"] = sum(counts["nodes_by_label"].values())
    counts["total_relationships"] = sum(counts["relationships_by_type"].values())
    return edges, counts
