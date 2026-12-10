"""Bounded graph-only RAG coordinator with live event streaming.

`run_events` is the single execution path: it yields (event_name, data) tuples *while* the
retrieval loop runs, so the SSE endpoint streams real progress. `run` consumes the same
generator and returns the final ChatResponse, keeping non-stream and stream semantics equal.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from graphrag.comparison import detect_comparison
from graphrag.corpus_overview import (
    detect_global_scope,
)
from graphrag.entity_linking import is_pronoun_reference
from graphrag.models import (
    CandidateEntity,
    ChatRequest,
    LinkedEntity,
    QueryIntent,
    QueryState,
    RouteName,
)
from graphrag.multi_hop import (
    catalog_id_mentions,
    detect_multi_hop,
)
from graphrag.question_prefix import strip_conversational_prefix
from graphrag.workflow.markers import (
    HYBRID_FALLBACK_ENTITY_TYPES,
    asks_open_paper_search,
    asks_research_content,
    mention_is_question_text,
)


class GraphEventsMixin:
    async def _run_graph_events(
        self, request: ChatRequest, history: list[dict[str, str]]
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        state = QueryState(question=request.question, max_iterations=self.settings.max_iterations)
        ambiguous_candidates: list[CandidateEntity] = []

        yield (
            "start",
            {
                "mode": self.settings.app_mode,
                "llm": self.settings.llm_provider,
                "graph": self.settings.graph_provider,
            },
        )

        # Code-owned routing reads the question without a "Quick question:" / "Cho mình hỏi:"
        # lead-in: its words can match catalog names and hide a global question.
        routing_question = strip_conversational_prefix(request.question)

        # Exact live-catalog names found verbatim in the question (trusted entity spans).
        catalog_mentions = await self.linker.catalog_mentions(routing_question)

        # --- Multi-hop chain (code-owned, runs before the LLM parse) ----------------------
        # A question that needs several graph steps (Method -> Paper -> Author -> Institution)
        # cannot be expressed as one catalog intent. When the question names catalog entities
        # and asks for a type that is 2+ schema steps away, walk that path directly.
        # The decision uses the question text only, not a parsed intent: the 0.6B parser often
        # labels these questions shared_papers/method_trends. The detector itself leaves
        # questions with a dedicated template (author_path, coauthor_affiliations,
        # shared_papers, citations) and every one-step question to the normal flow.
        # Catalog ids are accepted too: after an ambiguous name the user re-asks with an id.
        id_mentions = catalog_id_mentions(routing_question, await self.repository.entity_catalog())

        # --- Global / corpus-level question (code-owned, runs before the LLM parse) ---------
        # "Các chủ đề chính của toàn bộ corpus?" names no entity, so every entity route would
        # ask for a name, and top-k fallbacks only see a few papers. Summarise the whole corpus
        # instead (communities -> per-community reports -> corpus-wide themes and trends).
        global_question = detect_global_scope(routing_question, [*id_mentions, *catalog_mentions])
        if global_question is not None:
            async for event in self._answer_global(request, state, global_question):
                yield event
            return

        # --- Comparison of two named papers / authors (code-owned) ---------------------------
        # "Bài nào sớm hơn: X hay Y?", "Ai nhiều bài hơn: A hay B?", "A và B có viết chung không?"
        comparison_plan = detect_comparison(routing_question, [*id_mentions, *catalog_mentions])
        if comparison_plan is not None:
            linked_pair = await self._link_comparison_anchors(comparison_plan)
            if linked_pair is not None:
                async for event in self._answer_comparison(request, state, comparison_plan, linked_pair):
                    yield event
                return

        multi_hop_plan = detect_multi_hop(
            routing_question, [*id_mentions, *catalog_mentions], state.max_iterations
        )
        if multi_hop_plan is not None:
            linked_anchors, ambiguous_anchor = await self._link_multi_hop_anchors(multi_hop_plan)
            if ambiguous_anchor is not None:
                for event in self._multi_hop_ambiguous(request, state, multi_hop_plan, ambiguous_anchor):
                    yield event
                return
            if linked_anchors is not None:
                async for event in self._answer_multi_hop(request, state, multi_hop_plan, linked_anchors):
                    yield event
                return

        intent, parse_degraded, parse_error = await self._parse_phase(
            request, history, catalog_mentions, state
        )
        if parse_error is not None:
            yield "done", parse_error.model_dump(mode="json")
            return

        yield (
            "parse",
            {
                "route": intent.route.value,
                "intent": intent.intent.value,
                "parse_source": intent.parse_source,
                "entities": [entity.model_dump(mode="json") for entity in intent.entities],
                "missing_fields": intent.missing_fields,
            },
        )

        intent = await self._rescue_entities(request, history, intent, catalog_mentions, state)

        # --- Route dispatch -------------------------------------------------
        # A research-content question the parser could not map to a catalog name first tries
        # concept linking (graph answer for the node the nearest papers share), then hybrid
        # text search, and only then gives up.
        concept: tuple[QueryIntent, LinkedEntity] | None = None
        if intent.route == RouteName.OUT_OF_SCOPE or intent.unsupported:
            if asks_research_content(request.question):
                concept = await self._try_concept_link(request.question, state, intent)
                if concept is not None:
                    intent = concept[0]
                    yield "query_result", state.trace[-1].model_dump(mode="json")
            if concept is None:
                if asks_research_content(request.question) and await self._try_hybrid(
                    request.question, state
                ):
                    yield "query_result", state.trace[-1].model_dump(mode="json")
                    for event in self._finish(state, request, ambiguous_candidates, intent):
                        yield event
                    return
                state.status = "out_of_scope"
                state.stop_reason = "unsupported_intent"
                grounded = await self.answer_generator.generate(request.question, [], state.status)
                self._apply_answer(state, grounded)
                state.llm_calls += 1
                for event in self._finish(state, request, ambiguous_candidates, intent):
                    yield event
                return

        if intent.route == RouteName.CHAT_HISTORY:
            state.status = "answered"
            state.stop_reason = "chat_history"
            state.answer = await self.answer_generator.generate_from_history(request.question, history)
            state.llm_calls += 1
            for event in self._finish(state, request, ambiguous_candidates, intent):
                yield event
            return

        if intent.route == RouteName.CLARIFY:
            state.status = "clarify"
            state.stop_reason = "clarify_missing_fields"
            state.answer = self._clarify_question(intent.missing_fields)
            for event in self._finish(state, request, ambiguous_candidates, intent):
                yield event
            return

        if intent.intent.value == "unknown":
            if parse_degraded and catalog_mentions:
                # The model parse failed and neither catalog layer could resolve the requested
                # relationship, but the question names real entities: ask, never guess or refuse.
                intent = intent.model_copy(update={"route": RouteName.CLARIFY})
                state.status = "clarify"
                state.stop_reason = "clarify_missing_fields"
                state.answer = self._clarify_question(intent.missing_fields)
                for event in self._finish(state, request, ambiguous_candidates, intent):
                    yield event
                return
            # A pronoun-style reference with no resolvable antecedent is under-referenced, not
            # off-topic: ask for the missing name instead of refusing.
            if is_pronoun_reference(request.question):
                intent = intent.model_copy(update={"route": RouteName.CLARIFY})
                state.status = "clarify"
                state.stop_reason = "clarify_missing_fields"
                state.answer = self._clarify_question(intent.missing_fields)
                for event in self._finish(state, request, ambiguous_candidates, intent):
                    yield event
                return
            # GRAPH_QA route but no catalog intent: for a research content question try concept
            # linking, then abstract text search; otherwise treat as out-of-scope, never guess.
            if asks_research_content(request.question):
                concept = await self._try_concept_link(request.question, state, intent)
                if concept is not None:
                    intent = concept[0]
                    yield "query_result", state.trace[-1].model_dump(mode="json")
            if concept is None:
                if asks_research_content(request.question) and await self._try_hybrid(
                    request.question, state
                ):
                    yield "query_result", state.trace[-1].model_dump(mode="json")
                    for event in self._finish(state, request, ambiguous_candidates, intent):
                        yield event
                    return
                state.status = "out_of_scope"
                state.stop_reason = "unsupported_intent"
                grounded = await self.answer_generator.generate(request.question, [], state.status)
                self._apply_answer(state, grounded)
                state.llm_calls += 1
                for event in self._finish(state, request, ambiguous_candidates, intent):
                    yield event
                return

        # --- Entity linking ---------------------------------------------------
        if concept is not None:
            # Concept linking already resolved the node by id; no name matching needed.
            linked_results: list[LinkedEntity | None] = [concept[1]]
        else:
            linked_results = await self.linker.link_all(intent.entities)
        for mention, linked in zip(intent.entities, linked_results, strict=True):
            if linked is None:
                # A free-text topic/technique missing from the catalog may still be a graph
                # concept under another name (concept linking), or be discussed in abstracts
                # (hybrid text search). Try both before answering not_found.
                vocabulary_gap = mention.type in HYBRID_FALLBACK_ENTITY_TYPES or (
                    mention.type == "Paper"
                    and (
                        mention_is_question_text(mention.text)
                        or (not catalog_mentions and asks_open_paper_search(request.question))
                    )
                )
                if vocabulary_gap:
                    concept = await self._try_concept_link(request.question, state, intent)
                if concept is not None:
                    # The concept replaces the whole parse: content intents carry one entity.
                    intent, concept_entity = concept
                    yield "query_result", state.trace[-1].model_dump(mode="json")
                    state.linked_entities = [concept_entity]
                    break
                if vocabulary_gap and await self._try_hybrid(
                    request.question, state
                ):
                    yield "query_result", state.trace[-1].model_dump(mode="json")
                    for event in self._finish(state, request, ambiguous_candidates, intent):
                        yield event
                    return
                state.status = "not_found"
                state.stop_reason = "entity_not_found"
                state.answer = (
                    "Không nối được một thực thể trong câu hỏi với graph. Hãy dùng tên đầy đủ hoặc ID."
                )
                for event in self._finish(state, request, ambiguous_candidates, intent):
                    yield event
                return
            if linked.is_ambiguous:
                ambiguous_candidates.extend(linked.ambiguous_candidates)
            state.linked_entities.append(linked)

        yield (
            "linked",
            {
                "status": "ok",
                "linked": [entity.model_dump(mode="json") for entity in state.linked_entities],
                "ambiguity": [item.model_dump(mode="json") for item in ambiguous_candidates],
            },
        )

        if ambiguous_candidates:
            state.status = "ambiguous"
            state.stop_reason = "ambiguous_entity"
            state.answer = "Tên này khớp nhiều node. Hãy chọn một ID cụ thể rồi hỏi lại."
            for event in self._finish(state, request, ambiguous_candidates, intent):
                yield event
            return

        # --- Plan + bounded retrieval loop -------------------------------------
        try:
            queue = self.planner.plan(intent, state.linked_entities, page_size=request.page_size)
        except ValueError as error:
            state.status = "not_found"
            state.stop_reason = "missing_required_entity"
            state.answer = str(error)
            for event in self._finish(state, request, ambiguous_candidates, intent):
                yield event
            return

        state.planned_steps = list(queue)
        state.goals_remaining = [step.fingerprint for step in queue]
        if not queue:
            state.status = "out_of_scope"
            state.stop_reason = "no_catalog_action"
            grounded = await self.answer_generator.generate(request.question, [], state.status)
            self._apply_answer(state, grounded)
            state.llm_calls += 1
            for event in self._finish(state, request, ambiguous_candidates, intent):
                yield event
            return

        async for event in self._retrieval_loop(request, state, intent, queue, ambiguous_candidates):
            yield event
        if state.stop_reason == "missing_entity":
            return

        async for event in self._finalize_events(request, state, intent, ambiguous_candidates):
            yield event
