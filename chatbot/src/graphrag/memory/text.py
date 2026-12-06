"""Chatbot memory: short-term session window, rolling summary, and semantic facts.

One class per strategy (see docs/MEMORY_PLAN.md):

- `ConversationMemory` keeps the recent messages of each session in RAM (short-term memory)
  and folds older messages into a rolling summary with `Summarizer` (summarization).
- `SemanticMemoryStore` keeps server-verified facts per user across sessions (semantic memory).
- `MemoryManager` is the single entry point. The workflow calls `prepare` before a turn and
  `record` after it, so the graph workflow itself still only sees a plain `history` list.

Pattern labels: the in-process session dict with TTL + LRU eviction and the rolling summary are
common industry patterns for chat memory. Storing facts as JSON with embeddings is a custom
choice for this single-process coursework app (a production system would use a vector DB).
"""

from __future__ import annotations

from graphrag.llm.base import LLMProvider
from graphrag.llm.prompts import SUMMARY_SYSTEM, build_summary_user
from graphrag.memory.base import MAX_SUMMARY_CHARS, logger


def clip_text(text: str, limit: int) -> str:
    """Keep the end of a long text: the newest part of a summary matters most."""
    if len(text) <= limit:
        return text
    return "…" + text[-(limit - 1):]


def normalize_command_text(question: str) -> str:
    return " ".join(question.casefold().split())


# --------------------------------------------------------------------------------------------
# Strategy 2: Summarization
# --------------------------------------------------------------------------------------------


def extractive_summary(previous_summary: str, messages: list[dict[str, str]]) -> str:
    """Deterministic fallback: keep the user's own questions verbatim.

    Verbatim questions keep every entity name, so "người đó" follow-ups still resolve even when
    the LLM summary fails.
    """
    user_questions = [message["content"] for message in messages if message.get("role") == "user"]
    parts: list[str] = []
    if previous_summary:
        parts.append(previous_summary)
    if user_questions:
        parts.append("Người dùng đã hỏi: " + " | ".join(user_questions) + ".")
    return " ".join(parts)


class Summarizer:
    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    async def summarize(self, previous_summary: str, messages: list[dict[str, str]]) -> str:
        llm_text = ""
        try:
            response = await self.llm.generate(
                [
                    {"role": "system", "content": SUMMARY_SYSTEM},
                    {"role": "user", "content": build_summary_user(previous_summary, messages)},
                ],
                temperature=0,
                max_tokens=400,
                json_mode=False,
            )
            llm_text = response.content.strip()
        except Exception as error:
            # A failed summary must never fail the user's answer; fall back below.
            logger.warning("memory summary LLM failed: %s", type(error).__name__)

        if not llm_text:
            return clip_text(extractive_summary(previous_summary, messages), MAX_SUMMARY_CHARS)
        return clip_text(llm_text, MAX_SUMMARY_CHARS)
