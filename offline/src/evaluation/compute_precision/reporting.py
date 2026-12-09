"""Compute precision from MANUAL review sheets for AFFILIATED_WITH, ORG_COAUTHORED_WITH, ACTIVE_IN.

Usage:
    uv run python -m src.evaluation.compute_precision --round 1
    uv run python -m src.evaluation.compute_precision --round 2          # pools round 1 + round 2 for round-2 types
    uv run python -m src.evaluation.compute_precision --round 1 --sheet1 path.csv --out-dir dir

Stops with exit code 2 and the offending rows if any label is missing/invalid. Never fills labels itself.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.evaluation.compute_precision.config import (
    FAIL_POINT,
    PASS_LOWER,
    SUGGESTIONS,
    TYPES,
)
from src.evaluation.compute_precision.stats import decide, type_stats
from src.evaluation.compute_precision.validation import read_sheet, validate
from src.evaluation.kg_accuracy import WILSON, proportion_ci  # noqa: E402


# ------------------------------------------------------------------------------------------------ round 2 sheet
def make_round2_sheet(types: list[str], prebuilt: Path, out: Path) -> int:
    if not types:
        return 0
    if out.exists():
        print(f"NOTE: {out} already exists; not overwritten")
        return -1
    raw = prebuilt.read_bytes().decode("utf-8-sig")
    rows = list(csv.DictReader(raw.splitlines(keepends=True)))
    keep = [r for r in rows if r["edge_type"] in types]
    with open(out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(keep)
    return len(keep)


# ------------------------------------------------------------------------------------------------ main
def fmt(x: float | None) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def run(round_no: int, sheet1: Path, sheet2: Path | None, out_dir: Path,
        prebuilt2: Path, round2_out: Path) -> int:
    rows1 = read_sheet(sheet1)
    probs = validate(rows1, sheet1.name)
    rows = list(rows1)
    if round_no == 2:
        if not sheet2 or not sheet2.exists():
            print(f"ERROR: round 2 requested but {sheet2} does not exist")
            return 2
        rows2 = read_sheet(sheet2)
        probs += validate(rows2, sheet2.name)
        rows += rows2
    if probs:
        print("LABELS INCOMPLETE OR INVALID - nothing computed:")
        for p in probs[:200]:
            print("  -", p)
        if len(probs) > 200:
            print(f"  ... and {len(probs) - 200} more")
        return 2

    r2_types = sorted({r["edge_type"] for r in rows if r.get("round") == "2"})
    result: dict[str, Any] = {"round": round_no, "decision_rule": {
        "variant_used_for_decision": "b (unverifiable counted as wrong)",
        "PASS": f"Wilson 95% lower bound >= {PASS_LOWER}", "FAIL": f"sample precision < {FAIL_POINT}",
        "NEEDS_ROUND_2": "otherwise (round 1 only)"}, "types": {}}
    for t in TYPES:
        # round 2 sheet only holds round-2 types, so pooling = all rows of the type across both sheets
        sub = [r for r in rows if r["edge_type"] == t]
        st = type_stats(sub)
        st["rounds_pooled"] = sorted({r.get("round", "1") for r in sub})
        st["decision"], st["reason"] = decide(st, 2 if t in r2_types else 1)
        if st["decision"] == "FAIL":
            st["suggestions"] = [{"error_type": e, "count": n, "suggestion": SUGGESTIONS[e]}
                                 for e, n in Counter(st["error_types"]).most_common()]
        result["types"][t] = st
    result["limitations"] = [
        "Two-stage sampling with a data-dependent stop: the reported Wilson intervals do not account for the decision to "
        "continue, so they are somewhat optimistic (slightly too narrow).",
        "Rows are stratified samples (institution frequency x evidence source) drawn with proportional allocation; the "
        "pooled precision is an unweighted sample estimate, close to but not exactly the population precision.",
    ]
    if round_no == 1:
        need = [t for t, s in result["types"].items() if s["decision"] == "NEEDS_ROUND_2"]
        result["round2_types"] = need
        n = make_round2_sheet(need, prebuilt2, round2_out)
        result["round2_sheet"] = str(round2_out) if need else None
        result["round2_rows_written"] = n

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"precision_round{round_no}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md = to_markdown(result)
    (out_dir / f"precision_round{round_no}.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def to_markdown(res: dict[str, Any]) -> str:
    L = [f"# Manual precision - round {res['round']}", "",
         "| edge type | n | correct | incorrect | unverifiable | (a) excl. unverifiable [Wilson95] | "
         "(b) unverifiable = wrong [Wilson95] | decision |", "|---|---|---|---|---|---|---|---|"]
    for t, s in res["types"].items():
        a, b = s["a_exclude_unverifiable"], s["b_unverifiable_as_wrong"]
        L.append(f"| {t} | {s['n']} | {s['correct']} | {s['incorrect']} | {s['unverifiable']} | "
                 f"{fmt(a['precision'])} [{fmt(a['wilson95'][0])}, {fmt(a['wilson95'][1])}] | "
                 f"{fmt(b['precision'])} [{fmt(b['wilson95'][0])}, {fmt(b['wilson95'][1])}] | {s['decision']} |")
    L += ["", "Decision rule (variant b): PASS if Wilson lower bound >= 0.90; FAIL if precision < 0.85; otherwise round 2.",
          "After round 2 a type is never declared PASS unless its lower bound >= 0.90 (NOT_ESTABLISHED otherwise).", ""]
    for t, s in res["types"].items():
        L.append(f"- {t}: {s['reason']}; rounds pooled {s['rounds_pooled']}; error types {s['error_types'] or '{}'}")
        for sug in s.get("suggestions", []):
            L.append(f"    - fix ({sug['error_type']} x{sug['count']}): {sug['suggestion']}")
    if res["round"] == 1:
        L.append("")
        L.append(f"Round 2 needed for: {res['round2_types'] or 'none'}" +
                 (f" -> sheet {res['round2_sheet']} ({res['round2_rows_written']} rows)" if res["round2_types"] else ""))
    L += ["", "Limitations:"] + [f"- {x}" for x in res["limitations"]]
    return "\n".join(L) + "\n"
