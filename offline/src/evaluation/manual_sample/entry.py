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

from src.evaluation.manual_sample.config import OVERLAP_PER_TYPE, PER_ROUND, SAMPLING, SEED, TYPES, read_edges_from_aura
from src.evaluation.manual_sample.context import Context
from src.evaluation.manual_sample.rows import build_rows, write_plain, write_sheet
from src.evaluation.manual_sample.sampling import stratify, two_round_sample



def git_state() -> dict[str, str]:
    def g(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"head": g("rev-parse", "HEAD"), "head_short": g("rev-parse", "--short", "HEAD"),
            "dirty_files": g("status", "--porcelain")}


# --------------------------------------------------------------------------------------------- main
def main(seed: int = SEED) -> int:
    load_env()
    setup_logging()
    out1 = EVAL / "review_sheet_round1.csv"
    if out1.exists() and any(r.get("label") for r in csv.DictReader(open(out1, encoding="utf-8-sig"))):
        log.error("%s already contains labels; refusing to overwrite", out1)
        return 2
    git = git_state()
    aura_edges, aura_counts = read_edges_from_aura()
    ctx = Context()
    local = derive_edges(ctx.rows)

    # --- integrity: AuraDB must hold exactly the local snapshot's edges for the 3 types
    mism = {}
    for t in TYPES:
        a = {(e["src"], e["dst"], tuple(sorted(e["pids"]))) for e in aura_edges[t]}
        l = {(e["from"], e["to"], tuple(e["evidence_paper_ids"])) for e in local[t]}
        if a != l:
            mism[t] = {"aura_only": len(a - l), "local_only": len(l - a)}
    if mism:
        log.error("AuraDB and local snapshot differ: %s - aborting", mism)
        return 3
    manifest = read_json(PROCESSED / "manifest.json")

    rng_master = random.Random(seed)
    round1, round2, strata_info = {}, {}, {}
    for t in TYPES:
        edges = [{"src": e["src"], "dst": e["dst"], "pids": sorted(e["pids"])} for e in aura_edges[t]]
        strata, info = stratify(ctx, t, edges)
        r1, r2 = two_round_sample(edges, strata, seed=rng_master.randrange(2**31))
        assert not {(e["src"], e["dst"]) for e in r1} & {(e["src"], e["dst"]) for e in r2}
        info["round1_by_stratum"] = dict(sorted(Counter(e["stratum"] for e in r1).items()))
        info["round2_by_stratum"] = dict(sorted(Counter(e["stratum"] for e in r2).items()))
        info["population"] = len(edges)
        round1[t], round2[t], strata_info[t] = r1, r2, info

    rows1 = build_rows(ctx, {t: [dict(e) for e in v] for t, v in round1.items()}, 1)
    ov_rng = random.Random(seed + 1)
    overlap_ids = set()
    for t in TYPES:
        ids = sorted(r["review_id"] for r in rows1 if r["edge_type"] == t)
        overlap_ids |= set(ov_rng.sample(ids, min(OVERLAP_PER_TYPE, len(ids))))
    for r in rows1:
        r["is_overlap"] = int(r["review_id"] in overlap_ids)
    rows2 = build_rows(ctx, {t: [dict(e) for e in v] for t, v in round2.items()}, 2)

    write_sheet(out1, rows1)
    write_sheet(EVAL / "review_sheet_round1_overlap_reviewer2.csv", [r for r in rows1 if r["is_overlap"]])
    # hidden from reviewers: strata + reserved round 2 (prebuilt in the same structure)
    write_plain(SAMPLING / "round1_strata.csv",
                [{"review_id": r["review_id"], "edge_type": r["edge_type"], "source_id": r["source_id"],
                  "target_id": r["target_id"], "stratum": s}
                 for r, s in _strata_for(rows1, round1)], ["review_id", "edge_type", "source_id", "target_id", "stratum"])
    write_sheet(SAMPLING / "round2_prebuilt_DO_NOT_REVIEW.csv", rows2)
    write_plain(SAMPLING / "round2_reserved.csv",
                [{"review_id": r["review_id"], "edge_type": r["edge_type"], "source_id": r["source_id"],
                  "target_id": r["target_id"], "stratum": s}
                 for r, s in _strata_for(rows2, round2)], ["review_id", "edge_type", "source_id", "target_id", "stratum"])
    meta = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seed": seed,
        "overlap_seed": seed + 1, "per_round_per_type": PER_ROUND, "overlap_per_type": OVERLAP_PER_TYPE,
        "git": {k: v for k, v in git.items() if k != "dirty_files"}, "git_dirty_files": git["dirty_files"].splitlines(),
        "aura_counts": aura_counts, "aura_matches_local_snapshot": True,
        "manifest_created_at_utc": manifest["created_at_utc"], "manifest_checksums": manifest["checksums"],
        "manifest_sha256": hashlib.sha256((PROCESSED / "manifest.json").read_bytes()).hexdigest(),
        "strata": strata_info,
        "round1_rows": len(rows1), "round1_distinct_anchor_papers": len({r["paper_id"] for r in rows1}),
        "round2_reserved_rows": len(rows2),
        "round1_supporting_papers_total": sum(r["n_supporting_papers"] for r in rows1),
    }
    write_json(SAMPLING / "sampling_meta.json", meta)
    log.info("round1: %d rows (%d anchor papers), overlap %d; round2 reserved %d", len(rows1),
             meta["round1_distinct_anchor_papers"], len(overlap_ids), len(rows2))
    print(meta["strata"])
    return 0


def _strata_for(rows: list[dict[str, Any]], sample: dict[str, list[dict[str, Any]]]):
    s = {(t, e["src"], e["dst"]): e["stratum"] for t, es in sample.items() for e in es}
    return [(r, s[(r["edge_type"], r["source_id"], r["target_id"])]) for r in rows]
