"""Bounded graph-only RAG coordinator with live event streaming.

`run_events` is the single execution path: it yields (event_name, data) tuples *while* the
retrieval loop runs, so the SSE endpoint streams real progress. `run` consumes the same
generator and returns the final ChatResponse, keeping non-stream and stream semantics equal.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

from graphrag.answer import GroundedAnswer, GroundedAnswerGenerator
from graphrag.concept_linking import ConceptLinker
from graphrag.corpus_overview import (
    AuthorCommunity,
)
from graphrag.entity_linking import EntityLinker
from graphrag.evidence import EvidenceNormalizer, build_answer_graph, build_citations
from graphrag.graph.base import GraphRepository
from graphrag.hybrid import (
    HybridRetriever,
)
from graphrag.intent_parser import (
    IntentParser,
)
from graphrag.memory import MemoryCommand, MemoryManager
from graphrag.models import (
    CandidateEntity,
    ChatRequest,
    ChatResponse,
    IntentName,
    NextDecision,
    QueryIntent,
    QueryState,
    RouteName,
)
from graphrag.next_step import NextStepDecider
from graphrag.planner import Planner
from graphrag.settings import Settings
from graphrag.workflow.comparison_flow import ComparisonMixin
from graphrag.workflow.global_flow import GlobalConceptMixin
from graphrag.workflow.graph_events import GraphEventsMixin
from graphrag.workflow.hybrid_flow import HybridMixin
from graphrag.workflow.multihop_flow import MultiHopMixin
from graphrag.workflow.parse_flow import ParseFlowMixin
from graphrag.workflow.retrieval_flow import RetrievalFlowMixin


class GraphRAGWorkflow(
    ParseFlowMixin,
    RetrievalFlowMixin,
    GraphEventsMixin,
    MultiHopMixin,
    GlobalConceptMixin,
    ComparisonMixin,
    HybridMixin,
):
    def __init__(
        self,
        settings: Settings,
        repository: GraphRepository,
        parser: IntentParser,
        linker: EntityLinker,
        planner: Planner,
        answer_generator: GroundedAnswerGenerator,
        next_step_decider: NextStepDecider | None = None,
        hybrid_retriever: HybridRetriever | None = None,
        concept_linker: ConceptLinker | None = None,
        author_communities: dict[str, AuthorCommunity] | None = None,
        memory: MemoryManager | None = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.parser = parser
        self.linker = linker
        self.planner = planner
        self.answer_generator = answer_generator
        self.next_step = next_step_decider
        self.hybrid = hybrid_retriever
        self.concept_linker = concept_linker
        # Author -> Louvain community, read once at startup. Empty: global answers report
        # that communities are unavailable and still summarise themes and trends.
        self.author_communities = author_communities or {}
        self.normalizer = EvidenceNormalizer()
        # No manager given (unit tests, old callers): stateless, client-provided history only.
        self.memory = memory or MemoryManager()

    async def run(self, request: ChatRequest) -> ChatResponse:
        final: ChatResponse | None = None
        async for name, data in self.run_events(request):
            if name == "done":
                final = ChatResponse.model_validate(data)
        if final is None:  # pragma: no cover - generator always ends with done
            return self._error_response("stream_ended_without_done", request.debug)
        return final

    async def run_events(self, request: ChatRequest) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Run one turn with memory around the graph workflow.

        Memory touches the turn at two points only: `prepare` builds the history before the
        graph workflow runs, and `record` stores the turn when the `done` event arrives. The
        graph workflow below has many `done` exits; wrapping here covers all of them.
        """
        prepared = await self.memory.prepare(request)
        command = self.memory.detect_command(request.question)
        command_facts_saved = 0
        if command is not None:
            command_answer, command_facts_saved = await self.memory.run_command(command, request)
            events = self._memory_command_events(request, command, command_answer)
        else:
            events = self._run_graph_events(request, prepared.history)

        async for name, data in events:
            if name == "done":
                response = ChatResponse.model_validate(data)
                memory_info = await self.memory.record(request, response, prepared.info)
                memory_info.facts_saved += command_facts_saved
                data = {**data, "memory": memory_info.model_dump()}
            yield name, data

    async def _memory_command_events(
        self, request: ChatRequest, command: MemoryCommand, answer: str
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Answer remember/forget/recall commands from semantic memory, without the graph."""
        yield (
            "start",
            {
                "mode": self.settings.app_mode,
                "llm": self.settings.llm_provider,
                "graph": self.settings.graph_provider,
            },
        )
        state = QueryState(question=request.question, max_iterations=self.settings.max_iterations)
        state.status = "answered"
        state.stop_reason = f"memory_{command.kind.value}"
        state.answer = answer
        intent = QueryIntent(
            route=RouteName.CHAT_HISTORY,
            intent=IntentName.UNKNOWN,
            parse_source="rules_fallback",
        )
        response = self._response(state, request.debug, [], intent)
        response = response.model_copy(
            update={"parsed_intent": "memory_command", "parse_source": "memory_rules"}
        )
        yield "answer", {"answer": response.answer, "status": response.status}
        yield "done", response.model_dump(mode="json")

    @staticmethod
    def _apply_answer(state: QueryState, grounded: GroundedAnswer) -> None:
        state.answer = grounded.text
        state.answer_values = grounded.values

    def _finish(
        self,
        state: QueryState,
        request: ChatRequest,
        ambiguous_candidates: list[CandidateEntity],
        intent: QueryIntent | None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        state.sources = build_citations(state.facts)
        response = self._response(state, request.debug, ambiguous_candidates, intent)
        yield "answer", {"answer": response.answer, "status": response.status}
        yield "done", response.model_dump(mode="json")

    @staticmethod
    def _decision_payload(iteration: int, decision: NextDecision, new_facts: int) -> dict[str, Any]:
        return {
            "iteration": iteration,
            "decision": decision.reason_code,
            "sufficient": decision.sufficient,
            "next_action": decision.next_action.value if decision.next_action else None,
            "new_facts": new_facts,
        }

    @staticmethod
    def _clarify_question(missing_fields: list[str]) -> str:
        if any("author" in field for field in missing_fields):
            return "Bạn muốn hỏi về tác giả nào? Hãy cho tôi tên tác giả cụ thể."
        if any("paper" in field for field in missing_fields):
            return "Bạn muốn hỏi về bài báo nào? Hãy cho tôi tiêu đề hoặc ID bài báo."
        return "Câu hỏi chưa rõ tham chiếu. Hãy cho biết tên tác giả, bài báo hoặc tổ chức cụ thể."

    def _response(
        self,
        state: QueryState,
        debug: bool,
        ambiguous_candidates: list[CandidateEntity],
        intent: QueryIntent | None = None,
    ) -> ChatResponse:
        watermark = None
        if self.settings.app_mode == "fake":
            watermark = "SIMULATED — no real LLM/DB"
        parsed_intent = intent.intent.value if intent is not None else None
        parse_source = intent.parse_source if intent is not None else None
        # Multi-hop answers are planned by code, not by one catalog intent.
        if state.retrieval_mode == "graph_multi_hop":
            parsed_intent = "multi_hop"
            parse_source = "multi_hop_rules"
        if state.retrieval_mode == "graph_global":
            parsed_intent = "corpus_overview"
            parse_source = "global_rules"
        if state.retrieval_mode == "graph_compare":
            parsed_intent = "comparison"
            parse_source = "comparison_rules"
        return ChatResponse(
            answer=state.answer,
            answer_values=state.answer_values,
            status=state.status,
            complete=state.status == "answered" and not state.truncated,
            iterations_used=state.iteration,
            stop_reason=state.stop_reason or "unknown",
            sources=state.sources,
            facts_count=len(state.facts),
            answer_graph=build_answer_graph(state.facts, state.linked_entities, state.sources),
            truncated=state.truncated,
            route=intent.route if intent is not None else None,
            parsed_intent=parsed_intent,
            parse_source=parse_source,
            parsed_entities=list(intent.entities) if intent is not None else [],
            linked_entities=list(state.linked_entities),
            entity_rescue=state.entity_rescue,
            retrieval_mode=state.retrieval_mode,
            llm_calls=state.llm_calls,
            trace=state.trace if debug and self.settings.debug_traces else None,
            provider_info={
                "mode": self.settings.app_mode,
                "llm": self.settings.llm_provider,
                "graph": self.settings.graph_provider,
            },
            ambiguous_candidates=ambiguous_candidates,
            watermark=watermark,
        )

    def _error_response(self, reason: str, debug: bool) -> ChatResponse:
        return ChatResponse(
            answer="Không thể xử lý câu hỏi do lỗi đầu vào mô hình. Không có kết quả giả được thay thế.",
            status="error",
            complete=False,
            iterations_used=0,
            stop_reason=reason,
            facts_count=0,
            trace=[] if debug else None,
            provider_info={
                "mode": self.settings.app_mode,
                "llm": self.settings.llm_provider,
                "graph": self.settings.graph_provider,
            },
            watermark="SIMULATED — no real LLM/DB" if self.settings.app_mode == "fake" else None,
        )
