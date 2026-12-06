"""Bounded graph-only RAG coordinator with live event streaming.

`run_events` is the single execution path: it yields (event_name, data) tuples *while* the
retrieval loop runs, so the SSE endpoint streams real progress. `run` consumes the same
generator and returns the final ChatResponse, keeping non-stream and stream semantics equal.
"""

from __future__ import annotations

import time

from graphrag.hybrid import (
    HybridResult,
    compose_hybrid_answer,
    compose_hybrid_supplement,
)
from graphrag.models import (
    QueryState,
    TraceStep,
)


class HybridMixin:

    async def _try_hybrid(self, question: str, state: QueryState) -> bool:
        """Run the vector + keyword fallback; on success fill state and return True.

        A failure (embedding model or index unavailable) is recorded in the trace as an error
        and the caller keeps its original graph-only answer: no fake data is substituted.
        """
        if self.hybrid is None or state.iteration >= state.max_iterations:
            return False
        started = time.perf_counter()
        try:
            result = await self.hybrid.search(question)
        except Exception as error:
            state.trace.append(
                TraceStep(
                    iteration=state.iteration,
                    action="hybrid_search",
                    status="error",
                    detail=f"hybrid_unavailable:{type(error).__name__}",
                )
            )
            return False
        duration_ms = int((time.perf_counter() - started) * 1000)
        state.iteration += 1
        # Any source other than "rule" means the keyword extractor called the LLM once.
        if result.keyword_source != "rule":
            state.llm_calls += 1
        state.trace.append(
            TraceStep(
                iteration=state.iteration,
                action="hybrid_search",
                records=len(result.hits),
                new_facts=len(result.facts),
                duration_ms=duration_ms,
                status="ok" if result.hits else "empty",
                detail=self._hybrid_trace_detail(result),
            )
        )
        if not result.hits or not result.facts:
            return False
        state.facts = list(result.facts)
        state.status = "answered"
        state.stop_reason = "hybrid_search"
        state.retrieval_mode = "hybrid"
        state.answer = compose_hybrid_answer(result.hits, result.concepts)
        state.answer_values = [hit.title for hit in result.hits]
        return True

    async def _add_hybrid_supplement(self, question: str, state: QueryState) -> bool:
        """Run hybrid after a catalog answer and append its passages as extra context.

        The catalog answer, status, answer_values and stop_reason stay unchanged: hybrid only
        adds facts (so the passages get citations) and one clearly labelled block at the end.
        It does not use the iteration budget, so it runs even when the catalog loop used it all.
        Returns True when a trace step was recorded (the caller streams it).
        """
        if self.hybrid is None or not self.settings.hybrid_supplement:
            return False
        started = time.perf_counter()
        try:
            result = await self.hybrid.search(question)
        except Exception as error:
            # Supplement only: the catalog answer stays; the failure is explicit in the trace.
            state.trace.append(
                TraceStep(
                    iteration=state.iteration,
                    action="hybrid_supplement",
                    status="error",
                    detail=f"hybrid_unavailable:{type(error).__name__}",
                )
            )
            return True
        duration_ms = int((time.perf_counter() - started) * 1000)
        if result.keyword_source != "rule":
            state.llm_calls += 1

        existing_fact_ids = {fact.fact_id for fact in state.facts}
        new_facts = [fact for fact in result.facts if fact.fact_id not in existing_fact_ids]
        state.trace.append(
            TraceStep(
                iteration=state.iteration,
                action="hybrid_supplement",
                records=len(result.hits),
                new_facts=len(new_facts),
                duration_ms=duration_ms,
                status="ok" if result.hits else "empty",
                detail=self._hybrid_trace_detail(result),
            )
        )
        if not result.hits or not new_facts:
            return True
        state.facts.extend(new_facts)
        supplement = compose_hybrid_supplement(result.hits, result.concepts)
        state.answer = f"{state.answer}\n\n{supplement}"
        return True

    @staticmethod
    def _hybrid_trace_detail(result: HybridResult) -> str:
        """Trace detail shared by the hybrid fallback and the hybrid supplement."""
        detail = (
            f"vector={result.vector_candidates} fulltext={result.fulltext_candidates} "
            f"keywords={','.join(result.keywords) or '-'} concepts={len(result.concepts)}"
        )
        if result.keyword_source != "rule":
            detail += f" keyword_source={result.keyword_source}"
        if result.fulltext_error:
            detail += f" fulltext_error:{result.fulltext_error}"
        if result.expansion_error:
            detail += f" expansion_error:{result.expansion_error}"
        return detail
