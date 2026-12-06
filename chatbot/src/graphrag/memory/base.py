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

import logging

from graphrag.intent_parser import CHAT_HISTORY_MARKERS

logger = logging.getLogger(__name__)

# Prefixes mark memory messages inside `history` so the model (and a reader of a trace) can
# tell them apart from real turns. Both are sent with the "assistant" role, because
# `HistoryMessage` rejects "system" to block prompt spoofing.
SUMMARY_PREFIX = "[Tóm tắt các lượt trước] "
FACTS_PREFIX = "[Ghi nhớ dài hạn] "

# `HistoryMessage.content` allows 2000 characters; the summary keeps room for its prefix.
MAX_MESSAGE_CHARS = 2000
MAX_SUMMARY_CHARS = 1500
MAX_NOTE_CHARS = 500

# The window may grow this many messages past `recent_messages` before a summary runs.
# Summarizing in batches of 2 turns (not every turn) halves the extra LLM calls.
SUMMARY_BATCH_MESSAGES = 4

# Statuses whose linked entities are trustworthy enough to keep as long-term interests.
FACT_STATUSES = {"answered", "partial"}

# Questions about earlier conversations get the newest facts even when the wording shares
# nothing with the stored entity names ("lần trước tôi hỏi về ai?").
PAST_CONVERSATION_MARKERS = (*CHAT_HISTORY_MARKERS, "lần trước", "trước đây", "đã hỏi")

REMEMBER_PREFIXES = (
    "hãy ghi nhớ rằng",
    "hãy ghi nhớ",
    "hãy nhớ rằng",
    "hãy nhớ là",
    "hãy nhớ",
    "ghi nhớ rằng",
    "ghi nhớ",
    "nhớ rằng",
    "remember that",
)
FORGET_MARKERS = (
    "quên những gì bạn nhớ",
    "quên hết",
    "quên mọi thứ",
    "quên tất cả",
    "xóa ghi nhớ",
    "xoá ghi nhớ",
    "forget everything",
    "forget about me",
)
RECALL_MARKERS = (
    "bạn nhớ gì về tôi",
    "bạn biết gì về tôi",
    "bạn đang ghi nhớ gì",
    "what do you remember about me",
)
