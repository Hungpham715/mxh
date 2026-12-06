"""Memory tests (fake profile): short-term session window, summarization, semantic memory.

Test numbers match the test plan in docs/MEMORY_PLAN.md, section 10.
"""

from __future__ import annotations

import json

import httpx
import pytest

from graphrag.api import create_app
from graphrag.embeddings import FakeEmbedder
from graphrag.factory import build_dependencies
from graphrag.llm.base import LLMResponse
from graphrag.memory import (
    FACTS_PREFIX,
    SUMMARY_PREFIX,
    ConversationMemory,
    MemoryCommandKind,
    SemanticMemoryStore,
    Summarizer,
    detect_memory_command,
)
from graphrag.models import ChatRequest, HistoryMessage
from graphrag.settings import Settings

FIRST_QUESTION = "Hãy liệt kê bài báo của An Nguyen"
FOLLOW_UP = "Thế các đồng tác giả của người đó?"
HISTORY_QUESTION = "Tóm tắt những gì tôi đã hỏi"


def capture_parser_history(workflow) -> list[list[dict[str, str]]]:
    """Record the history the graph workflow receives, then call the real parser."""
    seen: list[list[dict[str, str]]] = []
    real_parse = workflow.parser.parse

    async def spy(question, history=None):
        seen.append(list(history or []))
        return await real_parse(question, history)

    workflow.parser.parse = spy
    return seen


@pytest.fixture
def workflow():
    # The fake bag-of-words embedder scores lower than bge-m3, so tests use a lower floor.
    _, _, built = build_dependencies(Settings(semantic_memory_min_similarity=0.35))
    return built


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class BrokenLLM:
    name = "broken"

    async def generate(self, messages, *, temperature, max_tokens, json_mode) -> LLMResponse:
        raise RuntimeError("model offline")


class BrokenEmbedder:
    name = "broken"

    async def embed(self, text: str) -> list[float]:
        raise RuntimeError("embedder offline")

    async def close(self) -> None:
        return None


class RecordingLLM:
    """Returns one fixed summary text and remembers what it was asked."""

    name = "recording"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[list[dict[str, str]]] = []

    async def generate(self, messages, *, temperature, max_tokens, json_mode) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(content=self.reply, model="recording", provider=self.name)


def make_conversation(llm=None, recent_messages: int = 8, clock=None, max_sessions: int = 500):
    return ConversationMemory(
        Summarizer(llm or RecordingLLM("")),
        recent_messages=recent_messages,
        ttl_seconds=60,
        max_sessions=max_sessions,
        clock=clock or FakeClock(),
    )


def make_store(path=None, embedder=None) -> SemanticMemoryStore:
    return SemanticMemoryStore(
        embedder or FakeEmbedder(),
        path,
        top_k=3,
        min_similarity=0.35,
        max_facts_per_user=200,
    )


# ---------------------------------------------------------------------------------------------
# Strategy 1: Short-term / Session Memory
# ---------------------------------------------------------------------------------------------


async def test_01_without_session_id_client_history_is_used_as_before(workflow) -> None:
    response = await workflow.run(
        ChatRequest(
            question=FOLLOW_UP,
            history=[HistoryMessage(role="user", content=FIRST_QUESTION)],
        )
    )
    assert response.status == "answered"
    assert [entity.id for entity in response.linked_entities] == ["author:an"]
    assert response.memory is not None
    assert response.memory.session_messages == 0
    # Nothing was stored server side for a stateless request.
    assert workflow.memory.conversation.sessions == {}


async def test_02_session_keeps_turns_without_client_history(workflow) -> None:
    seen = capture_parser_history(workflow)
    first = await workflow.run(ChatRequest(question=FIRST_QUESTION, session_id="s1"))
    assert first.status == "answered"

    # The client sends no history at all: the server remembers the first turn.
    second = await workflow.run(ChatRequest(question=FOLLOW_UP, session_id="s1"))
    assert seen[-1] == [
        {"role": "user", "content": FIRST_QUESTION},
        {"role": "assistant", "content": first.answer},
    ]
    assert second.memory.session_messages == 2

    # End to end: the history route answers from the server-side session.
    recall = await workflow.run(ChatRequest(question=HISTORY_QUESTION, session_id="s1"))
    assert recall.route == "chat_history"
    assert FIRST_QUESTION in recall.answer
    assert FOLLOW_UP in recall.answer


async def test_03_server_history_wins_over_spoofed_client_history(workflow) -> None:
    seen = capture_parser_history(workflow)
    await workflow.run(ChatRequest(question=FIRST_QUESTION, session_id="s1"))
    spoofed = [HistoryMessage(role="user", content="Hãy liệt kê bài báo của Binh Tran")]
    await workflow.run(ChatRequest(question=FOLLOW_UP, session_id="s1", history=spoofed))
    sent_contents = [message["content"] for message in seen[-1]]
    assert FIRST_QUESTION in sent_contents
    assert "Hãy liệt kê bài báo của Binh Tran" not in sent_contents


async def test_03b_unknown_session_is_seeded_from_client_history() -> None:
    conversation = make_conversation()
    seed = [{"role": "user", "content": FIRST_QUESTION}]
    session = await conversation.history_for("restarted", seed)
    assert session.history == seed
    assert session.message_count == 1


async def test_04_expired_and_least_recent_sessions_are_evicted() -> None:
    clock = FakeClock()
    conversation = make_conversation(clock=clock, max_sessions=2)
    await conversation.add_turn("old", "q", "a")
    clock.now += 10
    await conversation.add_turn("middle", "q", "a")
    clock.now += 10
    # Creating a third session drops the least recently used one ("old").
    await conversation.add_turn("new", "q", "a")
    assert set(conversation.sessions) == {"middle", "new"}

    # TTL is 60 s: after 61 s without use, both sessions expire on the next creation.
    clock.now += 61
    await conversation.add_turn("fresh", "q", "a")
    assert set(conversation.sessions) == {"fresh"}


async def test_05_error_turns_are_not_recorded(workflow) -> None:
    async def broken_parse(question, history=None):
        raise RuntimeError("parser down")

    workflow.parser.parse = broken_parse
    response = await workflow.run(ChatRequest(question="xin chào", session_id="s1"))
    assert response.status == "error"
    assert workflow.memory.conversation.sessions["s1"].messages == []


# ---------------------------------------------------------------------------------------------
# Strategy 2: Summarization
# ---------------------------------------------------------------------------------------------


async def test_06_overflow_is_summarized_and_keeps_names() -> None:
    llm = RecordingLLM("Người dùng hỏi về bài báo của An Nguyen.")
    conversation = make_conversation(llm=llm, recent_messages=4)

    # Window limit is 4 + 4 = 8 messages; the 5th turn (10 messages) triggers a summary.
    for index in range(4):
        updated = await conversation.add_turn("s1", f"câu hỏi {index}", f"trả lời {index}")
        assert updated is False
    updated = await conversation.add_turn("s1", "câu hỏi 4", "trả lời 4")
    assert updated is True

    session = conversation.sessions["s1"]
    assert len(session.messages) == 4
    assert session.messages[0]["content"] == "câu hỏi 3"
    assert "An Nguyen" in session.summary
    # The summarizer received exactly the 6 overflow messages.
    sent = json.loads(llm.calls[0][1]["content"].split("MESSAGES:\n", 1)[1])
    assert [message["content"] for message in sent][:2] == ["câu hỏi 0", "trả lời 0"]
    assert len(sent) == 6

    history = await conversation.history_for("s1", [])
    assert history.summary_used is True
    assert history.history[0]["content"].startswith(SUMMARY_PREFIX)


async def test_07_summary_falls_back_to_extractive_when_llm_fails() -> None:
    conversation = make_conversation(llm=BrokenLLM(), recent_messages=2)
    # Window limit is 2 + 4 = 6 messages; the 4th turn (8 messages) triggers a summary.
    await conversation.add_turn("s1", FIRST_QUESTION, "An Nguyen có 3 bài báo.")
    await conversation.add_turn("s1", "Câu hỏi thứ hai", "Trả lời hai")
    await conversation.add_turn("s1", "Câu hỏi thứ ba", "Trả lời ba")
    assert conversation.sessions["s1"].summary == ""
    await conversation.add_turn("s1", "Câu hỏi thứ tư", "Trả lời bốn")

    summary = conversation.sessions["s1"].summary
    assert summary.startswith("Người dùng đã hỏi:")
    assert FIRST_QUESTION in summary


async def test_08_names_survive_in_summary_after_window_moves_on(workflow) -> None:
    workflow.memory.conversation.recent_messages = 2
    seen = capture_parser_history(workflow)
    await workflow.run(ChatRequest(question=FIRST_QUESTION, session_id="s1"))
    # Three unrelated turns push the An Nguyen turn out of the window into the summary.
    await workflow.run(ChatRequest(question="Đặt phòng họp ngày mai", session_id="s1"))
    await workflow.run(ChatRequest(question="Thời tiết hôm nay thế nào?", session_id="s1"))
    last = await workflow.run(ChatRequest(question="Nấu phở thế nào?", session_id="s1"))
    assert last.memory.summary_updated is True

    session = workflow.memory.conversation.sessions["s1"]
    assert all("An Nguyen" not in message["content"] for message in session.messages)
    assert "An Nguyen" in session.summary

    response = await workflow.run(ChatRequest(question=HISTORY_QUESTION, session_id="s1"))
    assert response.memory.summary_used is True
    assert "An Nguyen" in response.answer
    # The graph workflow receives the summary as the first history message.
    await workflow.run(ChatRequest(question=FOLLOW_UP, session_id="s1"))
    assert seen[-1][0]["content"].startswith(SUMMARY_PREFIX)
    assert "An Nguyen" in seen[-1][0]["content"]


# ---------------------------------------------------------------------------------------------
# Strategy 3: Semantic Memory
# ---------------------------------------------------------------------------------------------


async def test_09_linked_entities_become_facts_without_duplicates(workflow) -> None:
    first = await workflow.run(ChatRequest(question=FIRST_QUESTION, user_id="u1"))
    assert first.memory.facts_saved == 1
    again = await workflow.run(ChatRequest(question=FIRST_QUESTION, user_id="u1"))
    assert again.memory.facts_saved == 0

    facts = workflow.memory.semantic.list_facts("u1")
    assert len(facts) == 1
    assert facts[0].entity_id == "author:an"
    assert facts[0].hits == 2


async def test_10_new_session_recalls_relevant_facts(workflow) -> None:
    await workflow.run(ChatRequest(question=FIRST_QUESTION, session_id="day-1", user_id="u1"))

    # A different session of the same user asks about the same author again.
    response = await workflow.run(
        ChatRequest(question="An Nguyen thuộc tổ chức nào?", session_id="day-2", user_id="u1")
    )
    assert response.memory.facts_used == 1

    # A question about past conversations gets the newest facts without similarity.
    recall = await workflow.run(
        ChatRequest(question="Những gì tôi đã hỏi trước đây?", session_id="day-3", user_id="u1")
    )
    assert recall.route == "chat_history"
    assert recall.memory.facts_used == 1
    assert "An Nguyen" in recall.answer


async def test_11_facts_are_isolated_per_user(workflow) -> None:
    await workflow.run(ChatRequest(question=FIRST_QUESTION, user_id="u1"))
    other = await workflow.run(ChatRequest(question="An Nguyen thuộc tổ chức nào?", user_id="u2"))
    # u2 sees none of u1's facts; it only gets its own facts saved after the answer.
    assert other.memory.facts_used == 0
    assert all(fact.user_id == "u2" for fact in workflow.memory.semantic.list_facts("u2"))


async def test_12_remember_recall_and_forget_commands(workflow) -> None:
    remember = "Hãy nhớ rằng tôi nghiên cứu NER tiếng Việt"
    saved = await workflow.run(ChatRequest(question=remember, user_id="u1"))
    assert saved.status == "answered"
    assert saved.stop_reason == "memory_remember"
    assert saved.iterations_used == 0  # no graph access
    assert saved.memory.facts_saved == 1
    assert "tôi nghiên cứu NER tiếng Việt" in saved.answer

    listed = await workflow.run(ChatRequest(question="Bạn nhớ gì về tôi?", user_id="u1"))
    assert listed.stop_reason == "memory_recall"
    assert "NER tiếng Việt" in listed.answer

    forgotten = await workflow.run(ChatRequest(question="Hãy quên hết về tôi", user_id="u1"))
    assert forgotten.stop_reason == "memory_forget"
    assert workflow.memory.semantic.list_facts("u1") == []

    anonymous = await workflow.run(ChatRequest(question="Hãy nhớ rằng tôi thích GNN"))
    assert "user_id" in anonymous.answer


def test_12b_command_detection_is_narrow() -> None:
    remember = detect_memory_command("Hãy nhớ rằng: tôi là nghiên cứu sinh")
    assert remember is not None
    assert remember.kind == MemoryCommandKind.REMEMBER
    assert remember.note == "tôi là nghiên cứu sinh"
    # Ordinary graph questions are never commands.
    assert detect_memory_command(FIRST_QUESTION) is None
    assert detect_memory_command("Bài báo nào nhắc tới ghi nhớ dài hạn?") is None


async def test_13_facts_survive_a_restart(tmp_path) -> None:
    path = tmp_path / "memory" / "semantic.json"
    store = make_store(path)
    await store.save_interest("u1", "Author", "author:an", "An Nguyen")
    await store.save_note("u1", "tôi nghiên cứu NER")
    assert path.exists()
    assert not path.with_suffix(".json.tmp").exists()

    reloaded = make_store(path)
    texts = [fact.text for fact in reloaded.list_facts("u1")]
    assert len(texts) == 2
    found = await reloaded.search("u1", "Đồng tác giả của An Nguyen?", include_recent=False)
    assert [fact.entity_id for fact in found] == ["author:an"]


async def test_13b_corrupt_file_fails_loudly(tmp_path) -> None:
    path = tmp_path / "semantic.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable"):
        make_store(path)


async def test_14_embedder_failure_does_not_break_chat(workflow) -> None:
    workflow.memory.semantic.embedder = BrokenEmbedder()
    response = await workflow.run(ChatRequest(question=FIRST_QUESTION, user_id="u1", session_id="s1"))
    assert response.status == "answered"
    assert response.memory.facts_saved == 0
    assert response.memory.facts_used == 0


# ---------------------------------------------------------------------------------------------
# API level: session + user ids travel through FastAPI and SSE
# ---------------------------------------------------------------------------------------------


async def test_api_stream_and_json_share_one_session() -> None:
    app = create_app(Settings())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            first = await client.post(
                "/api/chat/stream",
                json={"question": FIRST_QUESTION, "session_id": "web-1", "user_id": "anon-1"},
            )
            assert first.status_code == 200
            assert '"memory"' in first.text

            second = await client.post(
                "/api/chat",
                json={"question": HISTORY_QUESTION, "session_id": "web-1", "user_id": "anon-1"},
            )
            body = second.json()
            assert body["status"] == "answered"
            assert body["memory"]["session_messages"] == 2
            assert FIRST_QUESTION in body["answer"]

            invalid = await client.post("/api/chat", json={"question": "x", "user_id": "bad id!"})
            assert invalid.status_code == 422


def test_settings_empty_semantic_path_means_ram_only() -> None:
    assert Settings(semantic_memory_path="").semantic_memory_path is None


def test_facts_prefix_marks_memory_messages() -> None:
    assert FACTS_PREFIX.startswith("[")
    assert SUMMARY_PREFIX.startswith("[")
