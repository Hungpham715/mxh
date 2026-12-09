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



# --------------------------------------------------------------------------------------------- context
class Context:
    """Local snapshot + raw source metadata used to print evidence for reviewers."""

    def __init__(self) -> None:
        rows = load_dataset(PROCESSED)
        self.rows = rows
        self.papers = {p["id"]: p for p in rows["papers.jsonl"]}
        self.authors = {a["id"]: a for a in rows["authors.jsonl"]}
        self.insts = {i["id"]: i for i in rows["institutions.jsonl"]}
        self.pos = {(r["paper_id"], r["author_id"]): r["position"] for r in rows["paper_authors.jsonl"]}
        self.aff = defaultdict(list)          # (paper, institution) -> [affiliation rows]
        self.aff_pa = {}                      # (paper, author, institution) -> row
        self.inst_papers: dict[str, set[str]] = defaultdict(set)
        for r in rows["affiliations.jsonl"]:
            self.aff[(r["paper_id"], r["institution_id"])].append(r)
            self.aff_pa[(r["paper_id"], r["author_id"], r["institution_id"])] = r
            self.inst_papers[r["institution_id"]].add(r["paper_id"])
        self.topic_span = {(r["paper_id"], r["topic_id"]): r["evidence_span"] for r in rows["paper_topics.jsonl"]}
        self.acl = {r["acl_id"]: r for r in read_jsonl(RAW / "acl_selected.jsonl")}
        self.arx = {r["arxiv_id"]: r for r in read_jsonl(RAW / "arxiv_selected.jsonl")}
        self.oa = {}
        for r in read_jsonl(RAW / "openalex_works.jsonl"):
            if r["openalex"]:
                self.oa[short_oa(r["openalex"]["id"])] = r["openalex"]

    def src(self, pid: str) -> dict[str, Any]:
        p = self.papers[pid]
        return self.acl[p["acl_id"]] if p["source_kind"] == "acl" else self.arx[p["arxiv_id"]]

    def pdf_url(self, pid: str) -> str:
        p = self.papers[pid]
        if p["source_kind"] == "acl":
            return f"https://aclanthology.org/{p['acl_id']}.pdf"
        return f"https://arxiv.org/pdf/{p['arxiv_id']}"

    def printed_name(self, pid: str, position: int) -> str:
        return self.src(pid)["authors"][position - 1]["name"]

    def acl_affiliation(self, pid: str, position: int) -> str | None:
        if self.papers[pid]["source_kind"] != "acl":
            return None
        return self.src(pid)["authors"][position - 1].get("raw_affiliation")

    def openalex_affiliation(self, pid: str, position: int) -> str | None:
        w = self.oa.get(self.papers[pid]["openalex_id"] or "")
        if not w:
            return None
        au = w.get("authorships") or []
        if position - 1 >= len(au):
            return None
        return "; ".join(au[position - 1].get("raw_affiliation_strings") or []) or None

    def author_lines(self, pid: str, aid: str) -> str:
        pos = self.pos[(pid, aid)]
        acl = self.acl_affiliation(pid, pos)
        oa = self.openalex_affiliation(pid, pos)
        acl_txt = f"'{acl}'" if acl else ("(không có trong metadata ACL)" if self.papers[pid]["source_kind"] == "acl"
                                          else "(bài arXiv: metadata không có affiliation – xem PDF)")
        return (f"  - vị trí {pos}: '{self.printed_name(pid, pos)}'\n"
                f"      affiliation in trong ACL Anthology: {acl_txt}\n"
                f"      affiliation theo OpenAlex (chuỗi gốc): {repr(oa) if oa else '(không có)'}")

    def paper_head(self, i: int, pid: str) -> str:
        p = self.papers[pid]
        return f"[P{i}] {p['title']} ({p['year']}) – {p['source_url']} – PDF: {self.pdf_url(pid)}"
