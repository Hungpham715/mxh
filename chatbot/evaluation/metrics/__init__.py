"""Transparent metrics; unavailable labels are reported as not_measured.

Honesty rules (per evaluation design):
- Nothing is hardcoded. Every rate is computed from per-case rows produced by a real run.
- Metrics that require labels the dataset does not carry return NOT_MEASURED.
- `label_level` states what the expected values are: "human_gold", "nonhuman_source_review"
  (explicitly not official independent gold), "silver" (source-validated by the pipeline),
  or "synthetic" (fixture smoke, never a benchmark).

Package layout (pure code motion from the original single module):

- ``scoring``: NOT_MEASURED, GOLD_LEVELS, and the pure scoring primitives
- ``rows``: per-row classification helpers and hop-group micro scores
- ``benchmark``: strict case accuracy (all/local/global) + micro answer-value P/R/F1
- ``summary``: the summarize() aggregation
"""

from __future__ import annotations

from evaluation.metrics.benchmark import benchmark_metrics
from evaluation.metrics.rows import (
    _add_hop_metrics,
    _entity_set,
    _first_integer,
    _micro_answer_scores,
    _route_match,
)
from evaluation.metrics.scoring import (
    GOLD_LEVELS,
    NOT_MEASURED,
    canonical_answer_text,
    factual_set_score,
    factual_value_set,
    percentile,
    precision_recall_f1,
    safe_divide,
    token_f1,
)
from evaluation.metrics.summary import summarize

__all__ = [
    "GOLD_LEVELS",
    "NOT_MEASURED",
    "_add_hop_metrics",
    "_entity_set",
    "_first_integer",
    "_micro_answer_scores",
    "_route_match",
    "benchmark_metrics",
    "canonical_answer_text",
    "factual_set_score",
    "factual_value_set",
    "percentile",
    "precision_recall_f1",
    "safe_divide",
    "summarize",
    "token_f1",
]
