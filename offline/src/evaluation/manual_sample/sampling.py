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

from src.evaluation.manual_sample.config import PER_ROUND
from src.evaluation.manual_sample.context import Context



# --------------------------------------------------------------------------------------------- strata
def _tier_thresholds(values: list[int]) -> tuple[int, int]:
    v = sorted(values)
    return v[len(v) // 3], v[(2 * len(v)) // 3]


def _tier(x: int, th: tuple[int, int]) -> str:
    return "low" if x <= th[0] else ("mid" if x <= th[1] else "high")


def stratify(ctx: Context, t: str, edges: list[dict[str, Any]]) -> tuple[dict[tuple[str, str], str], dict[str, Any]]:
    freq = {i: len(ps) for i, ps in ctx.inst_papers.items()}

    def key_freq(e):
        if t == "AFFILIATED_WITH":
            return freq.get(e["dst"], 0)
        if t == "ORG_COAUTHORED_WITH":
            return min(freq.get(e["src"], 0), freq.get(e["dst"], 0))
        return freq.get(e["src"], 0)

    def conf(e):
        pids = e["pids"]
        if t == "AFFILIATED_WITH":
            ok = any(ctx.aff_pa.get((p, e["src"], e["dst"]), {}).get("affiliation_check") == "acl_agrees" for p in pids)
            return "acl_backed" if ok else "openalex_only"
        if t == "ORG_COAUTHORED_WITH":
            for p in pids:
                xs = {r["author_id"] for r in ctx.aff[(p, e["src"])] if r.get("affiliation_check") == "acl_agrees"}
                ys = {r["author_id"] for r in ctx.aff[(p, e["dst"])] if r.get("affiliation_check") == "acl_agrees"}
                if any(x != y for x in xs for y in ys):
                    return "acl_backed"
            return "openalex_only"
        n = sum(1 for p in pids if any(r.get("affiliation_check") == "acl_agrees" for r in ctx.aff[(p, e["src"])]))
        return "acl_backed" if n >= 2 else "openalex_only"

    th = _tier_thresholds([key_freq(e) for e in edges])
    strata = {(e["src"], e["dst"]): f"{_tier(key_freq(e), th)}|{conf(e)}" for e in edges}
    info = {"frequency_key": {"AFFILIATED_WITH": "papers of target institution",
                              "ORG_COAUTHORED_WITH": "min(papers of the two institutions)",
                              "ACTIVE_IN": "papers of source institution"}[t],
            "tier_thresholds(low<=a, mid<=b, high>b)": list(th),
            "confidence_definition": {"AFFILIATED_WITH": "acl_backed if any evidence authorship has an ACL-printed affiliation agreeing",
                                      "ORG_COAUTHORED_WITH": "acl_backed if on some paper two different authors have ACL-agreeing rows",
                                      "ACTIVE_IN": "acl_backed if >=2 evidence papers carry the institution via an ACL-agreeing row"}[t],
            "population_by_stratum": dict(sorted(Counter(strata.values()).items()))}
    return strata, info


def allocate(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Proportional allocation (largest remainder), capped by stratum size."""
    total = sum(sizes.values())
    if total <= n:
        return dict(sizes)
    raw = {k: n * v / total for k, v in sizes.items()}
    alloc = {k: min(int(raw[k]), sizes[k]) for k in sizes}
    rest = n - sum(alloc.values())
    for k in sorted(sizes, key=lambda k: (-(raw[k] - int(raw[k])), k)):
        if rest == 0:
            break
        if alloc[k] < sizes[k]:
            alloc[k] += 1
            rest -= 1
    return alloc


def two_round_sample(edges: list[dict[str, Any]], strata: dict[tuple[str, str], str], seed: int,
                     per_round: int = PER_ROUND) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in sorted(edges, key=lambda e: (e["src"], e["dst"])):
        by[strata[(e["src"], e["dst"])]].append(e)
    for k in sorted(by):
        rng.shuffle(by[k])
    a1 = allocate({k: len(v) for k, v in by.items()}, per_round)
    r1 = [e for k in sorted(by) for e in by[k][: a1[k]]]
    rem = {k: len(v) - a1[k] for k, v in by.items()}
    a2 = allocate(rem, per_round)
    r2 = [e for k in sorted(by) for e in by[k][a1[k]: a1[k] + a2[k]]]
    for e in r1 + r2:
        e["stratum"] = strata[(e["src"], e["dst"])]
    return r1, r2
