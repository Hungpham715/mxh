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

from dataclasses import dataclass
from enum import StrEnum

from graphrag.memory.base import FORGET_MARKERS, RECALL_MARKERS, REMEMBER_PREFIXES
from graphrag.memory.text import normalize_command_text
from graphrag.models import MemoryInfo

# --------------------------------------------------------------------------------------------
# User commands for semantic memory
# --------------------------------------------------------------------------------------------


class MemoryCommandKind(StrEnum):
    REMEMBER = "remember"
    FORGET = "forget"
    RECALL = "recall"


@dataclass
class MemoryCommand:
    kind: MemoryCommandKind
    note: str = ""


def detect_memory_command(question: str) -> MemoryCommand | None:
    normalized = normalize_command_text(question)

    for marker in FORGET_MARKERS:
        if marker in normalized:
            return MemoryCommand(MemoryCommandKind.FORGET)

    for marker in RECALL_MARKERS:
        if marker in normalized:
            return MemoryCommand(MemoryCommandKind.RECALL)

    for prefix in REMEMBER_PREFIXES:
        if normalized.startswith(prefix):
            # Cut the prefix from the original text so the note keeps its casing.
            stripped = " ".join(question.split())
            note = stripped[len(prefix):].strip(" :,.-")
            if note:
                return MemoryCommand(MemoryCommandKind.REMEMBER, note=note)
            return None
    return None


# --------------------------------------------------------------------------------------------
# Single entry point used by the workflow
# --------------------------------------------------------------------------------------------


@dataclass
class PreparedMemory:
    history: list[dict[str, str]]
    info: MemoryInfo
