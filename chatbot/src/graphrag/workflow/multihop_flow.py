"""Bounded graph-only RAG coordinator with live event streaming.

`run_events` is the single execution path: it yields (event_name, data) tuples *while* the
retrieval loop runs, so the SSE endpoint streams real progress. `run` consumes the same
generator and returns the final ChatResponse, keeping non-stream and stream semantics equal.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

from graphrag.models import (
    ChatRequest,
    IntentName,
    LinkedEntity,
    QueryIntent,
    QueryState,
    RouteName,
    TraceStep,
)
from graphrag.multi_hop import (
    MultiHopPlan,
    compose_outcome,
    run_plan,
)


class MultiHopMixin:

    # --- helpers ---------------------------------------------------------------

    async def _link_multi_hop_anchors(
        self, plan: MultiHopPlan
    ) -> tuple[list[LinkedEntity] | None, LinkedEntity | None]:
        """Link every anchor to one catalog node.

        Returns (linked anchors, None) on success, (None, the ambiguous anchor) when a name is
        shared by several nodes, and (None, None) when an anchor cannot be linked (the caller
        then keeps the normal flow).
        """
        linked_anchors: list[LinkedEntity] = []
        for mention in plan.anchors:
            linked = await self.linker.link(mention)
            if linked is None:
                return None, None
            if linked.is_ambiguous:
                return None, linked
            linked_anchors.append(linked)
        return linked_anchors, None

    def _multi_hop_ambiguous(
        self,
        request: ChatRequest,
        state: QueryState,
        plan: MultiHopPlan,
        ambiguous_anchor: LinkedEntity,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Ask the user to pick one node; the example re-asks the same question with an id."""
        intent = QueryIntent(
            route=RouteName.GRAPH_QA,
            intent=IntentName.UNKNOWN,
            entities=list(plan.anchors),
            parse_source="rules_fallback",
        )
        candidates = ambiguous_anchor.ambiguous_candidates
        candidate_lines = [
            f"- {candidate.id} ({candidate.label}: {candidate.name})" for candidate in candidates
        ]
        example_question = request.question.replace(ambiguous_anchor.name, candidates[0].id)
        state.retrieval_mode = "graph_multi_hop"
        state.status = "ambiguous"
        state.stop_reason = "ambiguous_entity"
        state.answer = (
            f"Tên «{ambiguous_anchor.name}» khớp nhiều node trong graph:\n"
            + "\n".join(candidate_lines)
            + f"\n\nHãy hỏi lại và thay tên bằng ID, ví dụ: «{example_question}»"
        )
        yield from self._finish(state, request, list(candidates), intent)

    async def _answer_multi_hop(
        self,
        request: ChatRequest,
        state: QueryState,
        plan: MultiHopPlan,
        linked_anchors: list[LinkedEntity],
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        # No LLM parse ran. This internal intent only carries route + anchors; `_response`
        # reports parsed_intent "multi_hop" and parse_source "multi_hop_rules".
        intent = QueryIntent(
            route=RouteName.GRAPH_QA,
            intent=IntentName.UNKNOWN,
            entities=list(plan.anchors),
            parse_source="rules_fallback",
        )
        state.linked_entities = linked_anchors
        state.retrieval_mode = "graph_multi_hop"
        state.entity_rescue = "multi_hop_catalog"
        path_names = [[edge.name for edge in path] for path in plan.paths]
        yield (
            "parse",
            {
                "route": intent.route.value,
                "intent": "multi_hop",
                "parse_source": "multi_hop_rules",
                "entities": [entity.model_dump(mode="json") for entity in intent.entities],
                "missing_fields": [],
                "multi_hop": {
                    "mode": plan.mode,
                    "target": plan.target_kind,
                    "paths": path_names,
                    "tail": [edge.name for edge in plan.tail],
                },
            },
        )
        yield (
            "linked",
            {
                "status": "ok",
                "linked": [entity.model_dump(mode="json") for entity in linked_anchors],
                "ambiguity": [],
            },
        )

        try:
            walks = await run_plan(self.repository, plan, linked_anchors)
        except Exception as error:
            state.status = "error"
            state.stop_reason = f"graph_error:{type(error).__name__}"
            state.answer = "Lỗi khi truy vấn graph. Không có kết quả giả được thay thế."
            state.trace.append(
                TraceStep(
                    iteration=state.iteration,
                    action="hop:error",
                    status="error",
                    detail=type(error).__name__,
                )
            )
            for event in self._finish(state, request, [], intent):
                yield event
            return

        for walk in walks:
            for level in walk.levels:
                state.iteration += 1
                state.trace.append(
                    TraceStep(
                        iteration=state.iteration,
                        action=f"hop:{level.edge.name}",
                        records=len(level.facts),
                        new_facts=len(level.facts),
                        duration_ms=level.duration_ms,
                        status="ok" if level.facts else "empty",
                        detail="results truncated" if level.truncated else None,
                    )
                )
                yield "query_result", state.trace[-1].model_dump(mode="json")

        outcome = compose_outcome(plan, walks, max_listed=request.page_size)
        state.status = outcome.status
        state.stop_reason = outcome.stop_reason
        state.answer = outcome.answer
        state.answer_values = outcome.values
        state.facts = outcome.facts
        state.truncated = outcome.truncated
        for event in self._finish(state, request, [], intent):
            yield event
