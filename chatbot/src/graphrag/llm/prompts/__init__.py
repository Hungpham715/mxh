"""Prompts keep model output constrained to validated application contracts.

The `build_*_user` helpers are the single source of truth for user-message layout; both the
runtime prompts for parsing and answering use the same catalog of supported tasks.

Package split of the former prompts.py module (project 300-line-per-file limit):
prompt texts and builders are unchanged, and this facade re-exports every public
name so `from graphrag.llm.prompts import ...` keeps working unchanged.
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
from graphrag.llm.prompts.builders import (
    build_answer_user,
    build_history_user,
    build_keywords_user,
    build_next_step_user,
    build_parse_user,
    build_summary_user,
    format_history,
)
from graphrag.llm.prompts.catalog import PARSE_SYSTEM, PROMPT_CATALOG
from graphrag.llm.prompts.routing import ROUTE_PARSE_SYSTEM, ROUTE_VERIFY_SYSTEM

__all__ = [
    "ANSWER_MODE_SYSTEM",
    "ANSWER_SYSTEM",
    "CATALOG_INTENT_VERIFY_SYSTEM",
    "HISTORY_SYSTEM",
    "KEYWORDS_SYSTEM",
    "NEXT_STEP_SYSTEM",
    "PARSE_SYSTEM",
    "PROMPT_CATALOG",
    "RELATION_TIE_BREAK_SYSTEM",
    "REQUESTED_FIELDS_SYSTEM",
    "ROUTE_PARSE_SYSTEM",
    "ROUTE_VERIFY_SYSTEM",
    "SUMMARY_SYSTEM",
    "build_answer_user",
    "build_history_user",
    "build_keywords_user",
    "build_next_step_user",
    "build_parse_user",
    "build_summary_user",
    "format_history",
]
