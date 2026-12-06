"""Bounded graph-only RAG coordinator with live event streaming.

`run_events` is the single execution path: it yields (event_name, data) tuples *while* the
retrieval loop runs, so the SSE endpoint streams real progress. `run` consumes the same
generator and returns the final ChatResponse, keeping non-stream and stream semantics equal.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

from graphrag.models import (
    CandidateEntity,
    ChatRequest,
    QueryIntent,
    QueryState,
    QueryStep,
    TraceStep,
)
from graphrag.planner import EXPECTED_FIELDS
from graphrag.sufficiency import hard_stop_reason


class RetrievalFlowMixin:
    async def _retrieval_loop(
        self,
        request: ChatRequest,
        state: QueryState,
        intent: QueryIntent,
        queue: list[QueryStep],
        ambiguous_candidates: list[CandidateEntity],
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Bounded plan/LLM retrieval loop. A missing_entity decision emits the final
        events here; the caller stops when state.stop_reason == 'missing_entity'.
        """
        existing_fact_ids: set[str] = set()
        new_fact_count = 0
        while state.iteration < state.max_iterations:
            step = queue.pop(0) if queue else None
            if step is None:
                # Queue exhausted: the LLM decides whether the question is answered or which
                # catalog action runs next. Hard guards (no progress / budget) stay in code.
                if self.next_step is None:
                    state.stop_reason = state.stop_reason or "sufficient"
                    break
                decision, llm_calls = await self.next_step.decide(
                    request.question,
                    intent.intent.value,
                    intent.requested_fields,
                    state,
                    new_fact_count,
                )
                state.llm_calls += llm_calls
                yield "decision", self._decision_payload(state.iteration, decision, new_fact_count)
                if decision.sufficient:
                    state.stop_reason = "sufficient"
                    break
                if decision.reason_code == "no_progress":
                    state.stop_reason = "no_progress"
                    break
                if decision.reason_code == "limit_reached":
                    state.stop_reason = "max_iterations"
                    break
                if decision.reason_code == "missing_entity":
                    state.status = "clarify"
                    state.stop_reason = "missing_entity"
                    state.answer = self._clarify_question(decision.missing_goals)
                    for event in self._finish(state, request, ambiguous_candidates, intent):
                        yield event
                    return
                if decision.reason_code == "invalid_decision" or decision.next_action is None:
                    state.stop_reason = "invalid_next_step"
                    break
                step = QueryStep(
                    action=decision.next_action,
                    params=decision.params or {},
                    expected_fields=EXPECTED_FIELDS[decision.next_action],
                    limit=request.page_size,
                )

            if step.fingerprint in state.seen_fingerprints:
                state.stop_reason = "duplicate_step"
                break

            started = time.perf_counter()
            state.seen_fingerprints.add(step.fingerprint)
            yield "query_start", {"iteration": state.iteration + 1, "action": step.action}
            try:
                result = await self.repository.execute(step)
            except Exception as error:
                state.status = "error"
                state.stop_reason = f"graph_error:{type(error).__name__}"
                state.trace.append(
                    TraceStep(
                        iteration=state.iteration,
                        action=step.action,
                        status="error",
                        detail=type(error).__name__,
                    )
                )
                yield "query_result", state.trace[-1].model_dump(mode="json")
                break

            state.iteration += 1
            if result.truncated:
                state.truncated = True
            new_facts = self.normalizer.normalize(result.records)
            delta = [fact for fact in new_facts if fact.fact_id not in existing_fact_ids]
            for fact in delta:
                existing_fact_ids.add(fact.fact_id)
            state.facts.extend(delta)
            state.executed.append(step)
            if step.fingerprint in state.goals_remaining:
                state.goals_remaining.remove(step.fingerprint)
            new_fact_count = len(delta)
            duration_ms = int((time.perf_counter() - started) * 1000)
            trace_step = TraceStep(
                iteration=state.iteration,
                action=step.action,
                records=len(result.records),
                new_facts=len(delta),
                duration_ms=duration_ms,
                status="ok" if result.records else "empty",
                detail="results truncated" if result.truncated else None,
            )
            state.trace.append(trace_step)
            yield "query_result", trace_step.model_dump(mode="json")

            # Code-owned guards after every executed step (no LLM involved).
            guard_stop = hard_stop_reason(state, new_fact_count, queue_empty=not queue)
            if guard_stop == "no_progress":
                state.stop_reason = "no_progress"
                yield (
                    "decision",
                    {
                        "iteration": state.iteration,
                        "decision": "no_progress",
                        "new_facts": 0,
                    },
                )
                break

    async def _finalize_events(
        self,
        request: ChatRequest,
        state: QueryState,
        intent: QueryIntent,
        ambiguous_candidates: list[CandidateEntity],
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Status resolution, grounded answer, hybrid supplement, and finish events."""
        if state.iteration >= state.max_iterations and state.stop_reason is None:
            state.stop_reason = "max_iterations"

        if state.status not in {"error", "clarify"}:
            if state.facts and state.stop_reason == "sufficient":
                state.status = "partial" if state.truncated else "answered"
            elif state.facts:
                state.status = "partial"
                state.stop_reason = state.stop_reason or "incomplete"
            else:
                state.status = "not_found"
                state.stop_reason = state.stop_reason or "empty_result"

        subject_name = state.linked_entities[0].name if state.linked_entities else None
        grounded = await self.answer_generator.generate(
            request.question,
            state.facts,
            state.status,
            truncated=state.truncated,
            requested_fields=intent.requested_fields,
            subject_name=subject_name,
        )
        self._apply_answer(state, grounded)
        if state.concept_note:
            state.answer = f"{state.concept_note}\n\n{state.answer}"
        if state.facts:
            state.llm_calls += 1
        # Hybrid supplement: the catalog answer is final; hybrid only adds related passages.
        # Skipped when the graph failed (error) or the user must clarify first.
        supplement_allowed = state.status in {"answered", "partial", "not_found"}
        if supplement_allowed and await self._add_hybrid_supplement(request.question, state):
            yield "query_result", state.trace[-1].model_dump(mode="json")
        for event in self._finish(state, request, ambiguous_candidates, intent):
            yield event
