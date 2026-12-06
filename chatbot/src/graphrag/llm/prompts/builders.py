"""Builders that assemble user messages from validated inputs.

Child module of the prompts package, split from the former prompts.py so that no
file exceeds the project 300-line-per-file limit. All moved code is verbatim.
"""

from __future__ import annotations

import json
from typing import Any


def format_history(history: list[dict[str, str]]) -> str:
    """Canonical JSON rendering of validated history turns (empty list renders as [])."""
    return json.dumps(history, ensure_ascii=False)


def build_parse_user(question: str, history: list[dict[str, str]]) -> str:
    return f"HISTORY:\n{format_history(history)}\nQUESTION:\n{question}"


def build_next_step_user(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def build_answer_user(
    question: str,
    status: str,
    facts: list[dict[str, Any]],
    truncated: bool = False,
    shown_count: int | None = None,
) -> str:
    facts_json = json.dumps(facts, ensure_ascii=False)
    truncation = "false"
    if truncated:
        shown = shown_count if shown_count is not None else len(facts)
        truncation = f"true (only the first {shown} results are shown; more exist)"
    return (
        f"QUESTION:\n{question}\nSTATUS:{status}\nRESULTS_TRUNCATED:{truncation}\nVERIFIED_FACTS:{facts_json}"
    )


def build_history_user(question: str, history: list[dict[str, str]]) -> str:
    return f"HISTORY:\n{format_history(history)}\nQUESTION:\n{question}"


def build_summary_user(previous_summary: str, messages: list[dict[str, str]]) -> str:
    return f"PREVIOUS_SUMMARY:\n{previous_summary}\nMESSAGES:\n{format_history(messages)}"


def build_keywords_user(question: str) -> str:
    return f"QUESTION:\n{question}"
