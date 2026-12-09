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

from src.evaluation.manual_sample.config import LABEL_COLUMNS, SHEET_COLUMNS, TOPIC_VI, TYPES
from src.evaluation.manual_sample.context import Context



# --------------------------------------------------------------------------------------------- sheet rows
def supporting(ctx: Context, pids: list[str]) -> str:
    return "\n".join(f"P{i}: {ctx.papers[p]['title']} ({ctx.papers[p]['year']}) | {ctx.papers[p]['source_url']}"
                     for i, p in enumerate(pids, 1))


def evidence(ctx: Context, t: str, e: dict[str, Any]) -> str:
    out = []
    if t == "AFFILIATED_WITH":
        for i, p in enumerate(e["pids"], 1):
            out.append(ctx.paper_head(i, p))
            out.append(f"  tác giả cần kiểm (theo vị trí):\n{ctx.author_lines(p, e['src'])}")
    elif t == "ORG_COAUTHORED_WITH":
        a, b = ctx.insts[e["src"]]["name"], ctx.insts[e["dst"]]["name"]
        for i, p in enumerate(e["pids"], 1):
            out.append(ctx.paper_head(i, p))
            for label, iid in ((a, e["src"]), (b, e["dst"])):
                out.append(f"  tác giả được gán '{label}':")
                for r in sorted(ctx.aff[(p, iid)], key=lambda r: ctx.pos[(p, r['author_id'])]):
                    out.append(ctx.author_lines(p, r["author_id"]))
    else:  # ACTIVE_IN
        topic = e["dst"].split(":", 1)[1]
        out.append(f"Chủ đề: {topic} ({TOPIC_VI[topic]}). Cần >= 2 bài thỏa: có tác giả khai báo tổ chức VÀ bài thuộc chủ đề.")
        for i, p in enumerate(e["pids"], 1):
            out.append(ctx.paper_head(i, p))
            out.append(f"  cụm từ trong title/abstract liên quan chủ đề: '{ctx.topic_span.get((p, topic), '')}'")
            out.append("  tác giả được gán tổ chức này:")
            for r in sorted(ctx.aff[(p, e["src"])], key=lambda r: ctx.pos[(p, r['author_id'])]):
                out.append(ctx.author_lines(p, r["author_id"]))
    return "\n".join(out)


def entity_name(ctx: Context, i: str) -> str:
    if i in ctx.authors:
        return ctx.authors[i]["name"]
    if i in ctx.insts:
        return ctx.insts[i]["name"]
    if i.startswith("topic:"):
        k = i.split(":", 1)[1]
        return f"{k} ({TOPIC_VI[k]})"
    return i


def build_rows(ctx: Context, sample: dict[str, list[dict[str, Any]]], round_no: int) -> list[dict[str, Any]]:
    # anchor each row on the evidence paper most shared within this round, so one opened PDF covers many rows
    pf = Counter(p for es in sample.values() for e in es for p in e["pids"])
    rows = []
    for t, es in sample.items():
        for e in es:
            anchor = max(e["pids"], key=lambda p: (pf[p], p))
            pids = [anchor] + [p for p in e["pids"] if p != anchor]
            e["pids"] = pids
            p = ctx.papers[anchor]
            rows.append({
                "review_id": "", "round": round_no, "is_overlap": 0, "edge_type": t,
                "source_id": e["src"], "source_name": entity_name(ctx, e["src"]),
                "target_id": e["dst"], "target_name": entity_name(ctx, e["dst"]),
                "paper_id": anchor, "paper_title": p["title"], "paper_url": p["source_url"], "pdf_url": ctx.pdf_url(anchor),
                "year": p["year"], "n_supporting_papers": len(pids), "supporting_papers": supporting(ctx, pids),
                "evidence_text": evidence(ctx, t, e), **{c: "" for c in LABEL_COLUMNS},
            })
    rows.sort(key=lambda r: (r["paper_id"], TYPES.index(r["edge_type"]), r["source_id"], r["target_id"]))
    prefix = {"AFFILIATED_WITH": "AFF", "ORG_COAUTHORED_WITH": "ORG", "ACTIVE_IN": "ACT"}
    for i, r in enumerate(rows, 1):
        r["review_id"] = f"R{round_no}-{i:03d}-{prefix[r['edge_type']]}"
    return rows


def write_sheet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:   # BOM so Excel detects UTF-8
        w = csv.DictWriter(fh, fieldnames=SHEET_COLUMNS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SHEET_COLUMNS})


def write_plain(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in fields} for r in rows])
