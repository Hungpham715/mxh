"""Stratified edge sampling + automated structural checks + source-evidence verification.

Two levels, kept strictly apart:
  * structural_checks.json  - every edge, machine checks of type/endpoints/thresholds/direction/dedup.
  * automated_labels.csv    - sampled edges re-verified against the raw source records (ACL XML, arXiv feed,
                              OpenAlex work JSON) cached on disk; label_origin = automated_preliminary.
  * manual_review_template.csv - blank sheet for human reviewers.
"""
from __future__ import annotations

import csv
import random
from collections import Counter
from typing import Any

from src.common import EVAL, PROCESSED, log, write_json
from src.data.contracts import load_dataset
from src.evaluation.sample_edges.verify import SourceIndex, Verifier
from src.graph.derive import MIN_TOPIC_PAPERS, REL_SCHEMA, REL_TYPES, derive_edges

__all__ = ["SourceIndex", "Verifier", "structural_checks", "run_sample", "FIELDS"]


def structural_checks(rows: dict[str, list[dict[str, Any]]], edges: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    papers = {p["id"] for p in rows["papers.jsonl"]}
    ids = {"Author": {a["id"] for a in rows["authors.jsonl"]}, "Paper": papers,
           "Institution": {i["id"] for i in rows["institutions.jsonl"]}, "Venue": {v["id"] for v in rows["venues.jsonl"]},
           "Topic": {f"topic:{t}" for t in ("llm", "mt", "qa", "retrieval", "summarization", "safety_eval")}}
    out: dict[str, Any] = {}
    invalid: list[dict[str, Any]] = []
    for t in REL_TYPES:
        fl, tl, undirected = REL_SCHEMA[t]
        c: Counter[str] = Counter()
        seen = set()
        for e in edges[t]:
            c["checked"] += 1
            probs = []
            if e["from"] not in ids[fl] or e["to"] not in ids[tl]:
                probs.append("endpoint")
            if not e["evidence_paper_ids"] or any(p not in papers for p in e["evidence_paper_ids"]):
                probs.append("evidence")
            key = (e["from"], e["to"])
            if key in seen or (undirected and (e["to"], e["from"]) in seen):
                probs.append("duplicate")
            seen.add(key)
            if undirected and not e["from"] < e["to"]:
                probs.append("non_canonical_pair")
            if e["from"] == e["to"]:
                probs.append("self_loop")
            if t in ("RESEARCHES", "ACTIVE_IN") and e["evidence_count"] < MIN_TOPIC_PAPERS:
                probs.append("threshold")
            if t == "CITES" and e["evidence_paper_ids"] != [e["from"]]:
                probs.append("direction")
            for p in probs:
                c[p] += 1
            if probs:
                c["invalid"] += 1
                if len(invalid) < 200:
                    invalid.append({"type": t, "from": e["from"], "to": e["to"], "problems": probs})
        out[t] = dict(c)
    write_json(EVAL / "invalid_edges_sample.json", invalid)
    return out


FIELDS = ["sample_id", "type", "from_id", "from_name", "to_id", "to_name", "evidence_paper_ids",
          "evidence_titles", "evidence_urls", "graph_count_type"]


def _name(rows_idx: dict[str, dict[str, Any]], i: str) -> str:
    r = rows_idx.get(i)
    return (r.get("name") or r.get("title") or i) if r else i


def run_sample(per_type: int = 20, seed: int = 20261107, tag: str | None = None) -> int:
    rows = load_dataset(PROCESSED)
    edges = derive_edges(rows)
    EVAL.mkdir(parents=True, exist_ok=True)
    sc = structural_checks(rows, edges)
    write_json(EVAL / "structural_checks.json", sc)
    idx: dict[str, dict[str, Any]] = {}
    for f in ("papers.jsonl", "authors.jsonl", "institutions.jsonl", "venues.jsonl"):
        idx.update({r["id"]: r for r in rows[f]})
    papers = {p["id"]: p for p in rows["papers.jsonl"]}
    rng = random.Random(seed)
    verifier = Verifier(rows)
    sample_rows, auto_rows = [], []
    for t in REL_TYPES:
        pool = sorted(edges[t], key=lambda e: (e["from"], e["to"]))
        pick = pool if len(pool) <= per_type else rng.sample(pool, per_type)
        for k, e in enumerate(pick, 1):
            sid = f"{t}-{k:02d}"
            pids = e["evidence_paper_ids"]
            sample_rows.append({
                "sample_id": sid, "type": t, "from_id": e["from"], "from_name": _name(idx, e["from"]),
                "to_id": e["to"], "to_name": _name(idx, e["to"]), "evidence_paper_ids": "|".join(pids[:5]),
                "evidence_titles": " || ".join(papers[p]["title"] for p in pids[:3]),
                "evidence_urls": " ".join(papers[p]["source_url"] for p in pids[:3]),
                "graph_count_type": len(pool)})
            label, reason, urls = verifier.verify(e)
            auto_rows.append({"sample_id": sid, "type": t, "label": label, "error_reason": "" if label == "correct" else reason,
                              "note": reason, "evidence_urls": " ".join(urls), "graph_count_type": len(pool),
                              "label_origin": "automated_preliminary"})
    suffix = f"_{tag}" if tag else ""
    with open(EVAL / f"samples{suffix}.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(sample_rows)
    with open(EVAL / f"automated_labels{suffix}.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(auto_rows[0]))
        w.writeheader()
        w.writerows(auto_rows)
    review_fields = FIELDS + [
        "reviewer",
        "reviewed_at_utc",
        "label",
        "error_reason",
        "note",
        "label_origin",
    ]
    review_path = EVAL / f"manual_review_template{suffix}.csv"
    with open(review_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=review_fields)
        writer.writeheader()
        for row in sample_rows:
            writer.writerow({**row, "label_origin": "human"})
    write_json(EVAL / f"sample_meta{suffix}.json", {"seed": seed, "per_type": per_type,
                                                   "n_samples": len(sample_rows),
                                                   "per_type_counts": dict(Counter(r["type"] for r in sample_rows)),
                                                   "review_template": review_path.name})
    log.info("sampled %d edges; automated labels: %s", len(sample_rows), dict(Counter(r["label"] for r in auto_rows)))
    return 0