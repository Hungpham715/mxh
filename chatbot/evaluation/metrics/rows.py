"""Per-row scoring helpers used while aggregating the summary.

`_entity_set`, `_route_match`, and `_first_integer` classify single evaluation rows;
`_micro_answer_scores` computes micro answer-value P/R/F1 for a group of rows and
`_add_hop_metrics` folds those per-hop-type scores into the summary dict.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from evaluation.metrics.scoring import (
    NOT_MEASURED,
    _answer_tokens,
    canonical_answer_text,
    safe_divide,
)


def _micro_answer_scores(rows: list[dict[str, Any]]) -> dict[str, float | str]:
    true_positive = false_positive = false_negative = 0
    scored = 0
    for row in rows:
        expected = row.get("expected_answer") or ""
        if not expected:
            continue
        predicted_counts = Counter(_answer_tokens(canonical_answer_text(row["prediction"])))
        expected_counts = Counter(_answer_tokens(expected))
        overlap = predicted_counts & expected_counts
        true_positive += sum(overlap.values())
        false_positive += sum((predicted_counts - overlap).values())
        false_negative += sum((expected_counts - overlap).values())
        scored += 1
    if not scored:
        return {
            "cases": 0,
            "accuracy_jaccard": NOT_MEASURED,
            "precision": NOT_MEASURED,
            "recall": NOT_MEASURED,
            "f1": NOT_MEASURED,
        }
    accuracy = safe_divide(true_positive, true_positive + false_positive + false_negative)
    precision = safe_divide(true_positive, true_positive + false_positive)
    recall = safe_divide(true_positive, true_positive + false_negative)
    if isinstance(precision, str) or isinstance(recall, str):
        f1: float | str = NOT_MEASURED
    else:
        f1 = safe_divide(2 * precision * recall, precision + recall)
    return {
        "cases": scored,
        "accuracy_jaccard": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _add_hop_metrics(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    for hop_type in ("single_hop", "explicit_multi_hop", "implicit_multi_hop"):
        group = [row for row in rows if row.get("hop_type") == hop_type]
        prefix = f"hop_{hop_type}"
        answer_scores = _micro_answer_scores(group)
        summary[f"{prefix}_cases"] = len(group)
        for key in ("accuracy_jaccard", "precision", "recall", "f1"):
            summary[f"{prefix}_{key}"] = answer_scores[key]
        summary[f"{prefix}_route_accuracy"] = (
            safe_divide(sum(_route_match(row) for row in group), len(group)) if group else NOT_MEASURED
        )
        summary[f"{prefix}_intent_accuracy"] = (
            safe_divide(
                sum(row["prediction"].get("parsed_intent") == row.get("expected_intent") for row in group),
                len(group),
            )
            if group
            else NOT_MEASURED
        )
        summary[f"{prefix}_status_accuracy"] = (
            safe_divide(sum(row["status_match"] for row in group), len(group)) if group else NOT_MEASURED
        )


def _entity_set(mentions: list[dict[str, Any]]) -> set[tuple[str, str]]:
    return {(str(item.get("text", "")).casefold().strip(), str(item.get("type", ""))) for item in mentions}


def _route_match(row: dict[str, Any]) -> bool:
    expected_route = row.get("expected_route")
    if expected_route is None:
        expected_status = row.get("expected_status")
        expected_route = "out_of_scope" if expected_status == "out_of_scope" else "graph_qa"
    return row["prediction"].get("route") == expected_route


def _first_integer(text: str) -> int | None:
    match = re.search(r"\b(\d+)\b", text or "")
    return int(match.group(1)) if match else None
