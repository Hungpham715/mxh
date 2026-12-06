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

from graphrag.embeddings import EmbeddingProvider
from graphrag.llm.base import LLMProvider
from graphrag.memory.base import (
    FACT_STATUSES,
    FACTS_PREFIX,
    MAX_MESSAGE_CHARS,
    PAST_CONVERSATION_MARKERS,
    logger,
)
from graphrag.memory.commands import MemoryCommand, MemoryCommandKind, PreparedMemory, detect_memory_command
from graphrag.memory.semantic import MemoryFact, SemanticMemoryStore
from graphrag.memory.session import ConversationMemory
from graphrag.memory.text import Summarizer, clip_text, normalize_command_text
from graphrag.models import ChatRequest, ChatResponse, MemoryInfo
from graphrag.settings import Settings


class MemoryManager:
    def __init__(
        self,
        conversation: ConversationMemory | None = None,
        semantic: SemanticMemoryStore | None = None,
    ) -> None:
        self.conversation = conversation
        self.semantic = semantic

    async def prepare(self, request: ChatRequest) -> PreparedMemory:
        """Build the history the workflow sees: [facts] + [summary] + recent messages."""
        client_history = [message.model_dump() for message in request.history]
        info = MemoryInfo()

        if self.conversation is not None and request.session_id:
            session = await self.conversation.history_for(request.session_id, client_history)
            history = session.history
            info.session_messages = session.message_count
            info.summary_used = session.summary_used
        else:
            # No session id: keep the old stateless behaviour (client-provided history).
            history = client_history

        facts = await self._relevant_facts(request)
        if facts:
            facts_text = " ".join(fact.text for fact in facts)
            facts_content = clip_text(FACTS_PREFIX + facts_text, MAX_MESSAGE_CHARS)
            facts_message = {"role": "assistant", "content": facts_content}
            history = [facts_message, *history]
            info.facts_used = len(facts)

        return PreparedMemory(history=history, info=info)

    async def record(self, request: ChatRequest, response: ChatResponse, info: MemoryInfo) -> MemoryInfo:
        """Store the finished turn. Memory errors are logged and never fail the answer."""
        updated = info.model_copy()
        if response.status == "error":
            return updated

        if self.conversation is not None and request.session_id:
            updated.summary_updated = await self.conversation.add_turn(
                request.session_id, request.question, response.answer
            )

        if self.semantic is None or not request.user_id or response.status not in FACT_STATUSES:
            return updated

        for entity in response.linked_entities:
            try:
                is_new = await self.semantic.save_interest(
                    request.user_id, entity.label, entity.id, entity.name
                )
            except Exception as error:
                logger.warning("semantic memory save failed: %s", type(error).__name__)
                continue
            if is_new:
                updated.facts_saved += 1
        return updated

    def detect_command(self, question: str) -> MemoryCommand | None:
        if self.semantic is None:
            return None
        return detect_memory_command(question)

    async def run_command(self, command: MemoryCommand, request: ChatRequest) -> tuple[str, int]:
        """Execute a remember/forget/recall command. Returns (answer, facts_saved)."""
        assert self.semantic is not None
        if not request.user_id:
            return (
                "Tôi chưa có mã người dùng (user_id) nên không thể lưu hay xóa ghi nhớ dài hạn.",
                0,
            )

        if command.kind == MemoryCommandKind.FORGET:
            removed = await self.semantic.forget(request.user_id)
            return f"Đã xóa {removed} ghi nhớ dài hạn về bạn.", 0

        if command.kind == MemoryCommandKind.RECALL:
            facts = self.semantic.list_facts(request.user_id)
            if not facts:
                return "Tôi chưa ghi nhớ điều gì về bạn.", 0
            listing = "\n".join(f"- {fact.text}" for fact in facts[:10])
            return f"Tôi đang ghi nhớ {len(facts)} điều về bạn. Mới nhất:\n{listing}", 0

        try:
            await self.semantic.save_note(request.user_id, command.note)
        except Exception as error:
            logger.warning("semantic memory note failed: %s", type(error).__name__)
            return "Không lưu được ghi nhớ do lỗi embedding. Hãy thử lại sau.", 0
        return f"Đã ghi nhớ: {command.note}", 1

    async def _relevant_facts(self, request: ChatRequest) -> list[MemoryFact]:
        if self.semantic is None or not request.user_id:
            return []
        normalized = normalize_command_text(request.question)
        asks_about_past = any(marker in normalized for marker in PAST_CONVERSATION_MARKERS)
        try:
            return await self.semantic.search(request.user_id, request.question, asks_about_past)
        except Exception as error:
            # Embedder down: answer without long-term memory instead of failing the question.
            logger.warning("semantic memory search failed: %s", type(error).__name__)
            return []


def build_memory_manager(settings: Settings, llm: LLMProvider, embedder: EmbeddingProvider) -> MemoryManager:
    conversation = None
    if settings.memory_enabled:
        conversation = ConversationMemory(
            Summarizer(llm),
            recent_messages=settings.memory_recent_messages,
            ttl_seconds=settings.memory_session_ttl_seconds,
            max_sessions=settings.memory_max_sessions,
        )

    semantic = None
    if settings.semantic_memory_enabled:
        semantic = SemanticMemoryStore(
            embedder,
            settings.semantic_memory_path,
            top_k=settings.semantic_memory_top_k,
            min_similarity=settings.semantic_memory_min_similarity,
            max_facts_per_user=settings.semantic_memory_max_facts,
        )
    return MemoryManager(conversation, semantic)
