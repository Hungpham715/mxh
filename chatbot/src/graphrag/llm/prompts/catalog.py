"""Catalog of every system prompt, keyed by its TASK name, plus the
backwards-compatible PARSE_SYSTEM alias for ROUTE_PARSE_SYSTEM.

Child module of the prompts package, split from the former prompts.py so that no
file exceeds the project 300-line-per-file limit. All moved code is verbatim.
"""

from graphrag.llm.prompts.answering import (
    ANSWER_SYSTEM,
    HISTORY_SYSTEM,
    NEXT_STEP_SYSTEM,
    SUMMARY_SYSTEM,
)
from graphrag.llm.prompts.auxiliary import (
    ANSWER_MODE_SYSTEM,
    CATALOG_INTENT_VERIFY_SYSTEM,
    KEYWORDS_SYSTEM,
    RELATION_TIE_BREAK_SYSTEM,
    REQUESTED_FIELDS_SYSTEM,
)
from graphrag.llm.prompts.routing import ROUTE_PARSE_SYSTEM, ROUTE_VERIFY_SYSTEM

# Every system prompt the chatbot sends, keyed by its TASK name. Tests use this catalog to
# check each prompt's contract (TASK header, JSON schema, fake-provider support) in one place.
PROMPT_CATALOG: dict[str, str] = {
    "ROUTE/PARSE": ROUTE_PARSE_SYSTEM,
    "ROUTE_VERIFY": ROUTE_VERIFY_SYSTEM,
    "CATALOG_INTENT_VERIFY": CATALOG_INTENT_VERIFY_SYSTEM,
    "RELATION_TIE_BREAK": RELATION_TIE_BREAK_SYSTEM,
    "REQUESTED_FIELDS": REQUESTED_FIELDS_SYSTEM,
    "ANSWER_MODE": ANSWER_MODE_SYSTEM,
    "NEXT_STEP": NEXT_STEP_SYSTEM,
    "ANSWER": ANSWER_SYSTEM,
    "HISTORY": HISTORY_SYSTEM,
    "SUMMARY": SUMMARY_SYSTEM,
    "QUERY_KEYWORDS": KEYWORDS_SYSTEM,
}


# Backwards-compatible alias used by older docs/tests.
PARSE_SYSTEM = ROUTE_PARSE_SYSTEM
