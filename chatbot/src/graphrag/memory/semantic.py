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
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from graphrag.embeddings import EmbeddingProvider, cosine
from graphrag.memory.base import MAX_NOTE_CHARS

# --------------------------------------------------------------------------------------------
# Strategy 3: Semantic Memory
# --------------------------------------------------------------------------------------------


@dataclass
class MemoryFact:
    fact_id: str
    user_id: str
    kind: str  # "interest" | "user_note"
    text: str
    entity_id: str | None
    vector: list[float]
    created_at: float
    last_seen: float
    hits: int = 1


def make_fact_id(user_id: str, kind: str, key: str) -> str:
    return hashlib.sha256(f"{user_id}|{kind}|{key}".encode()).hexdigest()[:16]


class SemanticMemoryStore:
    """Per-user facts with embeddings, kept in RAM and optionally in one JSON file."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        path: Path | None,
        top_k: int,
        min_similarity: float,
        max_facts_per_user: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.embedder = embedder
        self.path = path
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.max_facts_per_user = max_facts_per_user
        self.clock = clock
        self.facts: dict[str, list[MemoryFact]] = {}
        # One lock for the whole store: writes are rare and the file is shared by all users.
        self.lock = asyncio.Lock()
        self._load()

    async def save_interest(self, user_id: str, label: str, entity_id: str, name: str) -> bool:
        """Store one server-linked entity. Returns True only for a new fact."""
        fact_id = make_fact_id(user_id, "interest", entity_id)
        async with self.lock:
            existing = self._find(user_id, fact_id)
            if existing is not None:
                existing.hits += 1
                existing.last_seen = self.clock()
                self._save()
                return False

        # Embed only the name: a question that mentions the entity then scores high.
        # Embed outside the lock: a slow embedding call must not block other users.
        vector = await self.embedder.embed(name)
        text = f'Người dùng từng hỏi về {label} "{name}" ({entity_id}).'
        async with self.lock:
            if self._find(user_id, fact_id) is not None:
                return False
            self._add(MemoryFact(
                fact_id=fact_id,
                user_id=user_id,
                kind="interest",
                text=text,
                entity_id=entity_id,
                vector=vector,
                created_at=self.clock(),
                last_seen=self.clock(),
            ))
            self._save()
            return True

    async def save_note(self, user_id: str, note: str) -> MemoryFact:
        note = note[:MAX_NOTE_CHARS]
        fact_id = make_fact_id(user_id, "user_note", note.casefold())
        vector = await self.embedder.embed(note)
        async with self.lock:
            existing = self._find(user_id, fact_id)
            if existing is not None:
                existing.hits += 1
                existing.last_seen = self.clock()
                self._save()
                return existing
            fact = MemoryFact(
                fact_id=fact_id,
                user_id=user_id,
                kind="user_note",
                text=f"Người dùng nhờ ghi nhớ: {note}",
                entity_id=None,
                vector=vector,
                created_at=self.clock(),
                last_seen=self.clock(),
            )
            self._add(fact)
            self._save()
            return fact

    async def forget(self, user_id: str) -> int:
        async with self.lock:
            removed = self.facts.pop(user_id, [])
            self._save()
            return len(removed)

    def list_facts(self, user_id: str) -> list[MemoryFact]:
        """All facts of one user, newest first."""
        facts = list(self.facts.get(user_id, []))
        facts.sort(key=lambda fact: fact.last_seen, reverse=True)
        return facts

    async def search(self, user_id: str, question: str, include_recent: bool) -> list[MemoryFact]:
        user_facts = self.facts.get(user_id, [])
        if not user_facts:
            return []

        # A question about past conversations shares no words with entity names, so it gets
        # the newest facts directly instead of a similarity search.
        if include_recent:
            return self.list_facts(user_id)[: self.top_k]

        question_vector = await self.embedder.embed(question)
        scored: list[tuple[float, MemoryFact]] = []
        for fact in user_facts:
            if len(fact.vector) != len(question_vector):
                # Facts embedded by another model (fake vs real) cannot be compared.
                continue
            score = cosine(question_vector, fact.vector)
            if score >= self.min_similarity:
                scored.append((score, fact))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [fact for _, fact in scored[: self.top_k]]

    def _find(self, user_id: str, fact_id: str) -> MemoryFact | None:
        for fact in self.facts.get(user_id, []):
            if fact.fact_id == fact_id:
                return fact
        return None

    def _add(self, fact: MemoryFact) -> None:
        user_facts = self.facts.setdefault(fact.user_id, [])
        user_facts.append(fact)
        if len(user_facts) > self.max_facts_per_user:
            user_facts.sort(key=lambda item: item.last_seen)
            del user_facts[: len(user_facts) - self.max_facts_per_user]

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            facts = [MemoryFact(**item) for item in payload["facts"]]
        except (OSError, ValueError, KeyError, TypeError) as error:
            # Fail loudly: starting empty would overwrite the user's saved facts on next write.
            raise ValueError(f"semantic memory file is unreadable: {self.path}") from error
        for fact in facts:
            self.facts.setdefault(fact.user_id, []).append(fact)

    def _save(self) -> None:
        if self.path is None:
            return
        all_facts = [asdict(fact) for user_facts in self.facts.values() for fact in user_facts]
        payload = {"version": 1, "facts": all_facts}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write: a crash mid-write leaves the old file intact.
        temporary_path = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary_path, self.path)
