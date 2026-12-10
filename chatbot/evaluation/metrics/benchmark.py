"""Strict benchmark metrics for the public 600-case report.

Case accuracy (all / local / global): a case counts as correct only when the response
status matches, the route matches, and — for cases with a reference answer — the canonical
answer-value set matches EXACTLY (no partial credit). Refusal/clarify cases are scored on
status + route, their documented contract.

Micro precision / recall / F1 are computed over canonical answer-value sets across all
cases: hallucinated values on refusal cases count as false positives.

Global cases are the corpus-overview questions (provenance interaction_class "global");
every other case is local (single-entity or multi-hop graph search).
"""

from __future__ import annotations

from typing import Any

from evaluation.metrics.rows import _route_match
from evaluation.metrics.scoring import canonical_answer_text, factual_value_set


def _case_correct(row: dict[str, Any]) -> bool:
    if not row["status_match"] or not _route_match(row):
        return False
    expected = factual_value_set(row.get("expected_answer") or "")
    if not expected:
        return True
    predicted = factual_value_set(canonical_answer_text(row["prediction"]))
    return predicted == expected


def _accuracy(rows: list[dict[str, Any]]) -> float | str:
    if not rows:
        return "not_measured"
    return sum(_case_correct(row) for row in rows) / len(rows)


def benchmark_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The six public metrics: accuracy all/local/global + micro value P/R/F1."""
    global_rows = [row for row in rows if row.get("interaction_class") == "global"]
    local_rows = [row for row in rows if row.get("interaction_class") != "global"]
    true_positive = 0
    false_positive = 0
    false_negative = 0
    for row in rows:
        expected = factual_value_set(row.get("expected_answer") or "")
        predicted = factual_value_set(canonical_answer_text(row["prediction"]))
        true_positive += len(predicted & expected)
        false_positive += len(predicted - expected)
        false_negative += len(expected - predicted)
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 1.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 1.0
    )
    f1 = (
        2 * precision * recall / (precision + recall) if precision + recall else 0.0
    )
    return {
        "accuracy_all": _accuracy(rows),
        "accuracy_local": _accuracy(local_rows),
        "accuracy_global": _accuracy(global_rows),
        "answer_value_precision": precision,
        "answer_value_recall": recall,
        "answer_value_f1": f1,
    }