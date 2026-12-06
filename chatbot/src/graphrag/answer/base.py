"""Grounded answer generation; citations and answer values stay outside model control.

Two answer paths, both natural Vietnamese:
1. Short answers (<= 8 values): the LLM composes prose guided by few-shot examples in
   ANSWER_SYSTEM. The server accepts it only when every canonical value appears verbatim
   and the prose stays within a small wrapper budget; otherwise it falls back to path 2.
2. Deterministic composition: server-owned sentence templates embed the exact Cypher-derived
   values. Used for long lists (where a 0.6B model cannot reliably copy every value) and as
   the fallback for path 1. No model invention is possible on this path.

`GroundedAnswer.values` is the canonical value list embedded in the text. Evaluation scores
factual content on these values, independent of the natural-language wrapper.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from graphrag.models import GraphFact

# Beyond this size the LLM path is skipped entirely: copying dozens of long paper titles
# verbatim is not reliable for a 0.6B model, and the deterministic composer is exact.
LLM_PATH_MAX_VALUES = 8
LLM_PATH_MAX_VALUE_CHARS = 700
# Extra characters allowed around the copied values (greeting, subject phrase, punctuation).
LLM_PATH_WRAPPER_BUDGET = 300
# Value sets up to this size stay inline in one sentence; larger ones become numbered lines.
LIST_INLINE_LIMIT = 8
LIST_CLOSING = "Mình cần em nói rõ thêm về mục nào thì cứ hỏi em nhé."

COUNT_NOUNS = {
    "AUTHORED": "bài báo",
    "COAUTHORED_WITH": "đồng tác giả",
    "SHARED_PAPER_WITH": "bài viết chung",
    "AFFILIATED_WITH_ON_PAPER": "cơ quan được ghi nhận",
    "COAUTHOR_AFFILIATION_ON_SHARED_PAPER": "cơ quan của cộng sự",
    "HAS_LABELLED_PAPER": "bài báo",
    "USES_METHOD": "phương pháp",
    "EVALUATED_ON": "bộ dữ liệu",
    "ADDRESSES_TASK": "bài toán",
    "ORG_COAUTHORED_WITH": "tổ chức hợp tác",
}


@dataclass(frozen=True)
class GroundedAnswer:
    text: str
    values: list[str] = field(default_factory=list)


def _normalize_for_check(text: str) -> str:
    return re.sub(r"\s+", " ", text).casefold().strip()


def compose_grounded_answer(
    facts: list[GraphFact],
    subject_name: str | None = None,
    truncated: bool = False,
    status: str = "answered",
) -> GroundedAnswer:
    """Deterministic natural answer from verified facts (no LLM).

    Shared by the runtime fallback and the dataset builder so answer
    targets, expected labels, and runtime answers use one composition contract.
    """
    # Call-time import: the generator module imports this one, so a top-level import would be circular.
    from graphrag.answer.generator import GroundedAnswerGenerator

    values = GroundedAnswerGenerator.canonical_values(facts)
    text = GroundedAnswerGenerator.compose_natural(facts, values, subject_name, truncated, status)
    return GroundedAnswer(text, values=values)
