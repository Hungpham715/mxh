"""Comparison flow: two named entities, one deterministic comparison answer.

Code-owned routing (before the LLM parse) over trusted catalog names, the same project
convention as multi-hop and global questions. Each entity is read with one reviewed
read-only catalog template; the answer states both values and the winner.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

from graphrag.comparison import ComparisonPlan, compose_comparison, run_comparison
from graphrag.models import (
    ChatRequest,
    IntentName,
    LinkedEntity,
    QueryIntent,
    QueryState,
    RouteName,
    TraceStep,
)


class ComparisonMixin:
    async def _link_comparison_anchors(self, plan: ComparisonPlan) -> list[LinkedEntity] | None:
        """Both names must link to exactly one node; otherwise keep the normal flow."""
        linked_pair: list[LinkedEntity] = []
        for mention in plan.anchors:
            linked = await self.linker.link(mention)
            if linked is None or linked.is_ambiguous:
                return None
            linked_pair.append(linked)
        return linked_pair

    async def _answer_comparison(
        self,
        request: ChatRequest,
        state: QueryState,
        plan: ComparisonPlan,
        linked_pair: list[LinkedEntity],
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        # No LLM parse ran; `_response` reports parsed_intent "comparison".
        intent = QueryIntent(
            route=RouteName.GRAPH_QA,
            intent=IntentName.UNKNOWN,
            entities=list(plan.anchors),
            parse_source="rules_fallback",
        )
        state.linked_entities = linked_pair
        state.retrieval_mode = "graph_compare"
        yield (
            "parse",
            {
                "route": intent.route.value,
                "intent": "comparison",
                "parse_source": "comparison_rules",
                "entities": [entity.model_dump(mode="json") for entity in intent.entities],
                "missing_fields": [],
                "comparison": {"kind": plan.kind},
            },
        )
        started = time.perf_counter()
        try:
            steps, facts, truncated = await run_comparison(self.repository, plan, linked_pair)
        except Exception as error:
            state.status = "error"
            state.stop_reason = f"graph_error:{type(error).__name__}"
            state.answer = "Lỗi khi truy vấn graph. Không có kết quả giả được thay thế."
            for event in self._finish(state, request, [], intent):
                yield event
            return

        duration_ms = int((time.perf_counter() - started) * 1000)
        for step in steps:
            state.iteration += 1
            state.trace.append(
                TraceStep(
                    iteration=state.iteration,
                    action=step.action,
                    records=len(facts),
                    new_facts=len(facts),
                    duration_ms=duration_ms,
                    status="ok" if facts else "empty",
                    detail=f"comparison={plan.kind}",
                )
            )
            yield "query_result", state.trace[-1].model_dump(mode="json")

        outcome = compose_comparison(plan, linked_pair, facts, truncated)
        state.status = outcome.status
        state.stop_reason = outcome.stop_reason
        state.answer = outcome.answer
        state.answer_values = outcome.values
        state.facts = outcome.facts
        state.truncated = truncated
        for event in self._finish(state, request, [], intent):
            yield event