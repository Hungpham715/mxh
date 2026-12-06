"""Shared scoring primitives and constants for the evaluation metrics.

`NOT_MEASURED` and `GOLD_LEVELS` are the module-level constants; `safe_divide`,
`precision_recall_f1`, `token_f1`, `factual_value_set`, `factual_set_score`, `percentile`,
and `_answer_tokens` are the pure helpers every other metrics module builds on.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any

NOT_MEASURED = "not_measured"

GOLD_LEVELS = {"human_gold", "nonhuman_source_review", "silver"}


def safe_divide(numerator: float, denominator: float) -> float | str:
    if denominator == 0:
        return NOT_MEASURED
    return numerator / denominator


def precision_recall_f1(predicted: set[str], expected: set[str]) -> dict[str, float]:
    true_positive = len(predicted & expected)
    precision = safe_divide(true_positive, len(predicted)) if predicted else 1.0
    recall = safe_divide(true_positive, len(expected)) if expected else 1.0
    if isinstance(precision, str) or isinstance(recall, str):  # pragma: no cover - defensive
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    f1 = safe_divide(2 * precision * recall, precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1 if not isinstance(f1, str) else 0.0}


def token_f1(prediction: str, expected: str) -> float:
    predicted_tokens = _answer_tokens(prediction)
    expected_tokens = _answer_tokens(expected)
    if not predicted_tokens and not expected_tokens:
        return 1.0
    overlap = sum((Counter(predicted_tokens) & Counter(expected_tokens)).values())
    precision = safe_divide(overlap, len(predicted_tokens))
    recall = safe_divide(overlap, len(expected_tokens))
    f1 = safe_divide(2 * precision * recall, precision + recall)
    if isinstance(precision, str) or isinstance(recall, str) or isinstance(f1, str):
        return 0.0
    return f1


def _answer_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def canonical_answer_text(prediction: dict[str, Any]) -> str:
    """Answer content used for factual scoring.

    Newer runs expose `answer_values`: the server-owned canonical values embedded verbatim in
    the natural-language answer (the generation guard rejects any model prose that omits one).
    Scoring these values measures retrieval correctness without rewarding or penalizing the
    conversational wrapper. Older runs without the field fall back to the raw answer text.
    """
    values = prediction.get("answer_values")
    if isinstance(values, list) and values:
        return "; ".join(str(value) for value in values)
    return str(prediction.get("answer") or "")


def factual_value_set(text: str) -> set[str]:
    """Parse the evaluator's canonical semicolon/newline-separated answer-value contract."""
    values: set[str] = set()
    for item in re.split(r"[;\n]+", text or ""):
        normalized = unicodedata.normalize("NFKC", item).casefold()
        normalized = re.sub(r"\s+", " ", normalized).strip(" \t\r\n-•*._'\"“”")
        if normalized:
            values.add(normalized)
    return values


def factual_set_score(prediction: str, expected: str) -> dict[str, float]:
    """Exact set P/R/F1 over canonical factual values, independent of word frequency."""
    return precision_recall_f1(factual_value_set(prediction), factual_value_set(expected))


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]
