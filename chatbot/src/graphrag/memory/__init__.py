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

import asyncio
import hashlib
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path

from graphrag.embeddings import EmbeddingProvider, cosine
from graphrag.intent_parser import CHAT_HISTORY_MARKERS
from graphrag.llm.base import LLMProvider
from graphrag.llm.prompts import SUMMARY_SYSTEM, build_summary_user
from graphrag.memory.base import (
    FACT_STATUSES,
    FACTS_PREFIX,
    FORGET_MARKERS,
    MAX_MESSAGE_CHARS,
    MAX_NOTE_CHARS,
    MAX_SUMMARY_CHARS,
    PAST_CONVERSATION_MARKERS,
    RECALL_MARKERS,
    REMEMBER_PREFIXES,
    SUMMARY_BATCH_MESSAGES,
    SUMMARY_PREFIX,
    logger,
)
from graphrag.memory.commands import (
    MemoryCommand,
    MemoryCommandKind,
    PreparedMemory,
    detect_memory_command,
)
from graphrag.memory.manager import (
    MemoryManager,
    build_memory_manager,
)
from graphrag.memory.semantic import (
    MemoryFact,
    SemanticMemoryStore,
    make_fact_id,
)
from graphrag.memory.session import (
    ConversationMemory,
    SessionHistory,
    SessionMemory,
)
from graphrag.memory.text import (
    Summarizer,
    clip_text,
    extractive_summary,
    normalize_command_text,
)
from graphrag.models import ChatRequest, ChatResponse, MemoryInfo
from graphrag.settings import Settings

__all__ = [
    'CHAT_HISTORY_MARKERS',
    'Callable',
    'ChatRequest',
    'ChatResponse',
    'ConversationMemory',
    'EmbeddingProvider',
    'FACTS_PREFIX',
    'FACT_STATUSES',
    'FORGET_MARKERS',
    'LLMProvider',
    'MAX_MESSAGE_CHARS',
    'MAX_NOTE_CHARS',
    'MAX_SUMMARY_CHARS',
    'MemoryCommand',
    'MemoryCommandKind',
    'MemoryFact',
    'MemoryInfo',
    'MemoryManager',
    'PAST_CONVERSATION_MARKERS',
    'Path',
    'PreparedMemory',
    'RECALL_MARKERS',
    'REMEMBER_PREFIXES',
    'SUMMARY_BATCH_MESSAGES',
    'SUMMARY_PREFIX',
    'SUMMARY_SYSTEM',
    'SemanticMemoryStore',
    'SessionHistory',
    'SessionMemory',
    'Settings',
    'StrEnum',
    'Summarizer',
    'annotations',
    'asdict',
    'asyncio',
    'build_memory_manager',
    'build_summary_user',
    'clip_text',
    'cosine',
    'dataclass',
    'detect_memory_command',
    'extractive_summary',
    'field',
    'hashlib',
    'json',
    'logger',
    'logging',
    'make_fact_id',
    'normalize_command_text',
    'os',
    'time',
]
