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
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from graphrag.memory.base import MAX_MESSAGE_CHARS, SUMMARY_BATCH_MESSAGES, SUMMARY_PREFIX
from graphrag.memory.text import Summarizer

# --------------------------------------------------------------------------------------------
# Strategy 1: Short-term / Session Memory (+ the summary it owns)
# --------------------------------------------------------------------------------------------


@dataclass
class SessionMemory:
    messages: list[dict[str, str]] = field(default_factory=list)
    summary: str = ""
    last_used: float = 0.0
    # One lock per session: two requests of one session cannot interleave a summary update,
    # while different sessions never wait for each other.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class SessionHistory:
    history: list[dict[str, str]]
    message_count: int
    summary_used: bool


class ConversationMemory:
    def __init__(
        self,
        summarizer: Summarizer,
        recent_messages: int,
        ttl_seconds: float,
        max_sessions: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.summarizer = summarizer
        self.recent_messages = recent_messages
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self.clock = clock
        self.sessions: dict[str, SessionMemory] = {}

    async def history_for(self, session_id: str, client_history: list[dict[str, str]]) -> SessionHistory:
        """Return the server-owned history of a session.

        The client history is used only to seed a session the server does not know yet
        (for example after a server restart). After that the server copy wins.
        """
        session = self.sessions.get(session_id)
        if session is None:
            session = self._create_session(session_id)
            for message in client_history:
                session.messages.append(self._clip_message(message["role"], message["content"]))

        async with session.lock:
            session.last_used = self.clock()
            history: list[dict[str, str]] = []
            if session.summary:
                history.append({"role": "assistant", "content": SUMMARY_PREFIX + session.summary})
            history.extend(dict(message) for message in session.messages)
            return SessionHistory(
                history=history,
                message_count=len(session.messages),
                summary_used=bool(session.summary),
            )

    async def add_turn(self, session_id: str, question: str, answer: str) -> bool:
        """Append one question/answer turn. Returns True when a new summary was written."""
        session = self.sessions.get(session_id)
        if session is None:
            session = self._create_session(session_id)

        async with session.lock:
            session.messages.append(self._clip_message("user", question))
            session.messages.append(self._clip_message("assistant", answer))
            session.last_used = self.clock()

            window_limit = self.recent_messages + SUMMARY_BATCH_MESSAGES
            if len(session.messages) <= window_limit:
                return False

            overflow_count = len(session.messages) - self.recent_messages
            overflow = session.messages[:overflow_count]
            session.messages = session.messages[overflow_count:]
            session.summary = await self.summarizer.summarize(session.summary, overflow)
            return True

    def _create_session(self, session_id: str) -> SessionMemory:
        self._evict()
        session = SessionMemory(last_used=self.clock())
        self.sessions[session_id] = session
        return session

    def _evict(self) -> None:
        now = self.clock()
        expired = [
            session_id
            for session_id, session in self.sessions.items()
            if now - session.last_used > self.ttl_seconds
        ]
        for session_id in expired:
            del self.sessions[session_id]

        # Leave room for the session about to be created (LRU: drop the least recently used).
        while len(self.sessions) >= self.max_sessions:
            oldest_id = min(self.sessions, key=lambda key: self.sessions[key].last_used)
            del self.sessions[oldest_id]

    @staticmethod
    def _clip_message(role: str, content: str) -> dict[str, str]:
        return {"role": role, "content": content[:MAX_MESSAGE_CHARS]}
