"""Bounded graph-only RAG coordinator with live event streaming.

`run_events` is the single execution path: it yields (event_name, data) tuples *while* the
retrieval loop runs, so the SSE endpoint streams real progress. `run` consumes the same
generator and returns the final ChatResponse, keeping non-stream and stream semantics equal.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

from graphrag.concept_linking import CONCEPT_INTENTS, concept_note
from graphrag.corpus_overview import (
    GlobalQuestion,
    build_overview,
    compose_overview_answer,
    overview_facts,
    papers_from_rows,
    scope_papers,
)
from graphrag.models import (
    ChatRequest,
    EntityMention,
    IntentName,
    LinkedEntity,
    QueryIntent,
    QueryState,
    RouteName,
    TraceStep,
)
from graphrag.workflow.markers import CORPUS_PAPER_LIMIT


class GlobalConceptMixin:

    async def _answer_global(
        self,
        request: ChatRequest,
        state: QueryState,
        global_question: GlobalQuestion,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Answer a corpus-level question from one read of every paper (one iteration).

        A year or sub-field in the question restricts every count to that subset of papers.
        """
        focus = global_question.focus
        # No LLM parse ran. This internal intent only carries the route; `_response` reports
        # parsed_intent "corpus_overview" and parse_source "global_rules".
        intent = QueryIntent(
            route=RouteName.GRAPH_QA,
            intent=IntentName.UNKNOWN,
            parse_source="rules_fallback",
        )
        state.retrieval_mode = "graph_global"
        yield (
            "parse",
            {
                "route": intent.route.value,
                "intent": "corpus_overview",
                "parse_source": "global_rules",
                "entities": [],
                "missing_fields": [],
                "global": {
                    "focus": focus,
                    "year": global_question.year,
                    "domain": global_question.domain,
                },
            },
        )
        yield "query_start", {"iteration": 1, "action": "corpus_overview"}

        started = time.perf_counter()
        try:
            result = await self.repository.corpus_papers(CORPUS_PAPER_LIMIT)
        except Exception as error:
            state.status = "error"
            state.stop_reason = f"graph_error:{type(error).__name__}"
            state.answer = "Lỗi khi truy vấn graph. Không có kết quả giả được thay thế."
            state.trace.append(
                TraceStep(
                    iteration=state.iteration,
                    action="corpus_overview",
                    status="error",
                    detail=type(error).__name__,
                )
            )
            yield "query_result", state.trace[-1].model_dump(mode="json")
            for event in self._finish(state, request, [], intent):
                yield event
            return

        papers = scope_papers(
            papers_from_rows(result.records), global_question.year, global_question.domain
        )
        overview = build_overview(papers, self.author_communities)
        answer, values = compose_overview_answer(
            overview, focus, year=global_question.year, domain=global_question.domain
        )
        facts = overview_facts(overview)

        state.iteration += 1
        state.trace.append(
            TraceStep(
                iteration=state.iteration,
                action="corpus_overview",
                records=len(result.records),
                new_facts=len(facts),
                duration_ms=int((time.perf_counter() - started) * 1000),
                status="ok" if papers else "empty",
                detail=(
                    f"focus={focus} papers={overview.paper_count} "
                    f"communities={overview.community_total} themes={len(overview.themes)}"
                ),
            )
        )
        yield "query_result", state.trace[-1].model_dump(mode="json")

        state.facts = facts
        state.answer = answer
        state.answer_values = values
        state.truncated = result.truncated
        if not papers:
            state.status = "not_found"
            state.stop_reason = "empty_result"
        elif result.truncated:
            # A capped read would make every count wrong: say so instead of presenting it as complete.
            state.status = "partial"
            state.stop_reason = "corpus_truncated"
        else:
            state.status = "answered"
            state.stop_reason = "corpus_overview"
        for event in self._finish(state, request, [], intent):
            yield event

    async def _try_concept_link(
        self, question: str, state: QueryState, intent: QueryIntent
    ) -> tuple[QueryIntent, LinkedEntity] | None:
        """Find the graph concept the nearest papers share; return (new intent, linked node).

        On success the caller answers with the normal catalog template for that node. A failure
        (no clear node, embedding model or index unavailable) is recorded in the trace and
        returns None, so the caller continues with hybrid search exactly as before.
        """
        if self.concept_linker is None or state.iteration >= state.max_iterations:
            return None
        started = time.perf_counter()
        try:
            result = await self.concept_linker.find(question)
        except Exception as error:
            state.trace.append(
                TraceStep(
                    iteration=state.iteration,
                    action="concept_link",
                    status="error",
                    detail=f"concept_link_unavailable:{type(error).__name__}",
                )
            )
            return None
        duration_ms = int((time.perf_counter() - started) * 1000)
        top_candidates = [
            f"{match.label}:{match.name}={match.votes}/{match.node_papers}"
            for match in result.candidates[:3]
        ]
        detail = f"seeds={result.seed_count} top={';'.join(top_candidates) or '-'}"

        match = result.match
        linked = None
        if match is not None:
            # Verify the node through the live catalog by exact id (never trust a bare row).
            linked = await self.linker.link(EntityMention(text=match.node_id, type=match.label))
        state.iteration += 1
        state.trace.append(
            TraceStep(
                iteration=state.iteration,
                action="concept_link",
                records=1 if linked is not None else 0,
                duration_ms=duration_ms,
                status="ok" if linked is not None else "empty",
                detail=detail,
            )
        )
        if match is None or linked is None:
            return None

        concept_intent = intent.model_copy(
            update={
                "route": RouteName.GRAPH_QA,
                "intent": CONCEPT_INTENTS[match.label],
                "entities": [EntityMention(text=match.node_id, type=match.label)],
                "missing_fields": [],
                "unsupported": False,
            }
        )
        state.retrieval_mode = "graph_concept"
        state.concept_note = concept_note(match)
        return concept_intent, linked
