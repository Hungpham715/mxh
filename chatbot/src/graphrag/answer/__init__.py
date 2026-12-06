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

from graphrag.answer.base import (
    COUNT_NOUNS,
    LIST_CLOSING,
    LIST_INLINE_LIMIT,
    LLM_PATH_MAX_VALUE_CHARS,
    LLM_PATH_MAX_VALUES,
    LLM_PATH_WRAPPER_BUDGET,
    GroundedAnswer,
    _normalize_for_check,
    compose_grounded_answer,
)
from graphrag.answer.composition import (
    CompositionMixin,
)
from graphrag.answer.generator import (
    GroundedAnswerGenerator,
)
from graphrag.llm.base import LLMProvider
from graphrag.llm.prompts import ANSWER_SYSTEM, HISTORY_SYSTEM, build_answer_user, build_history_user
from graphrag.models import GraphFact

__all__ = [
    '_normalize_for_check',
    'ANSWER_SYSTEM',
    'COUNT_NOUNS',
    'CompositionMixin',
    'GraphFact',
    'GroundedAnswer',
    'GroundedAnswerGenerator',
    'HISTORY_SYSTEM',
    'LIST_CLOSING',
    'LIST_INLINE_LIMIT',
    'LLMProvider',
    'LLM_PATH_MAX_VALUES',
    'LLM_PATH_MAX_VALUE_CHARS',
    'LLM_PATH_WRAPPER_BUDGET',
    'annotations',
    'build_answer_user',
    'build_history_user',
    'compose_grounded_answer',
    'dataclass',
    'field',
    're',
]
