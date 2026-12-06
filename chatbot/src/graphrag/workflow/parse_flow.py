"""Bounded graph-only RAG coordinator with live event streaming.

`run_events` is the single execution path: it yields (event_name, data) tuples *while* the
retrieval loop runs, so the SSE endpoint streams real progress. `run` consumes the same
generator and returns the final ChatResponse, keeping non-stream and stream semantics equal.
"""

from __future__ import annotations

from graphrag.entity_linking import INTENT_REQUIRED_MENTIONS, is_pronoun_reference
from graphrag.intent_parser import (
    grounding_form,
    mentions_graph_vocabulary,
)
from graphrag.models import (
    ChatRequest,
    ChatResponse,
    EntityMention,
    IntentName,
    QueryIntent,
    QueryState,
    RouteName,
)


class ParseFlowMixin:
    async def _parse_phase(
        self,
        request: ChatRequest,
        history: list[dict[str, str]],
        catalog_mentions: list[EntityMention],
        state: QueryState,
    ) -> tuple[QueryIntent | None, bool, ChatResponse | None]:
        """Parse the question and run the catalog verification/repair layers.

        Returns (intent, parse_degraded, error_response). A non-None error_response
        means the caller must emit it as the done event and stop.
        """
        parse_degraded = False
        try:
            intent, parse_calls = await self.parser.parse(request.question, history)
            state.llm_calls += parse_calls
        except Exception as error:
            # A failed model parse must not kill a question that names exact catalog entities.
            # Degrade to an unknown intent and let the catalog repair + relation-cue layers
            # below resolve it; without catalog names there is nothing trusted to fall back on.
            if not catalog_mentions:
                return None, False, self._error_response(
                    f"intent_parse_error:{type(error).__name__}", request.debug
                )
            intent = QueryIntent(
                route=RouteName.GRAPH_QA,
                intent=IntentName.UNKNOWN,
                parse_source="rules_fallback",
            )
            parse_degraded = True

        # A 0.6B router can emit valid JSON while confusing relationships that use the same entity
        # type (for example coauthors vs author_papers). When exact live-catalog names are present,
        # give the LLM one focused verification turn. Intent selection remains with the model;
        # code only constrains accepted entities to trusted catalog spans (`catalog_mentions`).

        # Resolve an explicit "that paper" content follow-up only when history has one
        # unambiguous title verified against the live catalog.
        normalized_question = grounding_form(request.question)
        asks_paper_content = any(marker in normalized_question for marker in (
            "noi dung", "tom tat", "ve van de gi", "ve gi", "la gi", "dong gop",
        ))
        if (
            not catalog_mentions
            and is_pronoun_reference(request.question)
            and asks_paper_content
            and intent.intent == IntentName.UNKNOWN
        ):
            history_paper = await self.linker.rescue_mentions("paper_summary", request.question, history)
            if len(history_paper) == 1:
                intent = intent.model_copy(update={
                    "route": RouteName.GRAPH_QA,
                    "intent": IntentName.PAPER_SUMMARY,
                    "entities": history_paper,
                    "missing_fields": [],
                    "unsupported": False,
                })
                state.entity_rescue = "history_paper_reference"
        # Without any catalog backing, an entity-bearing graph parse may be a fabricated typed
        # span copied verbatim from the question (observed: "AI cho y tế" typed as Topic in a
        # general medical-AI question). Give the route one verification turn before linking;
        # a confirmed graph_qa still proceeds to honest not_found when the name is absent.
        # Pronoun-only references are excluded: the history rescue below already owns their
        # catalog-backed verification turn.
        weak_without_catalog = not catalog_mentions and (
            (intent.route == RouteName.CLARIFY and (intent.intent.value == "unknown" or not intent.entities))
            or (
                intent.route == RouteName.GRAPH_QA
                and bool(intent.entities)
                and not all(is_pronoun_reference(entity.text) for entity in intent.entities)
            )
        )
        if weak_without_catalog:
            verified_route, route_calls = await self.parser.verify_route_without_catalog(
                request.question, history, intent
            )
            state.llm_calls += route_calls
            # "clarify" is defined as a graph question with a missing reference. With no catalog
            # name, no history, and no graph-relation wording in the question, that label
            # contradicts the question itself (observed: a general medical-AI question): the
            # only consistent route is out_of_scope. Genuine under-referenced graph questions
            # keep their vocabulary and stay clarify.
            contradictory_clarify = (
                verified_route == RouteName.CLARIFY
                and not history
                and not mentions_graph_vocabulary(request.question)
            )
            if verified_route == RouteName.OUT_OF_SCOPE or contradictory_clarify:
                intent = intent.model_copy(
                    update={
                        "route": RouteName.OUT_OF_SCOPE,
                        "intent": IntentName.UNKNOWN,
                        "entities": [],
                        "missing_fields": [],
                        "unsupported": True,
                    }
                )
        required = INTENT_REQUIRED_MENTIONS.get(intent.intent.value)
        catalog_conflict = (
            required is not None
            and sum(mention.type == required[0] for mention in catalog_mentions) < required[1]
        )
        weak_parse = bool(catalog_mentions) and (
            intent.route == RouteName.OUT_OF_SCOPE or intent.intent.value == "unknown" or catalog_conflict
        )
        verify_graph_parse = bool(catalog_mentions) and intent.route in {
            RouteName.GRAPH_QA,
            RouteName.CLARIFY,
        }
        if weak_parse or verify_graph_parse:
            repaired, repair_calls = await self.parser.repair_with_catalog_context(
                request.question,
                history,
                intent,
                catalog_mentions,
            )
            state.llm_calls += repair_calls
            if repaired is not None:
                chosen = repaired.intent
                if repaired.intent != intent.intent and not catalog_conflict and required is not None:
                    chosen, arbitration_calls = await self.parser.choose_between_intents(
                        request.question,
                        intent.intent,
                        repaired.intent,
                    )
                    state.llm_calls += arbitration_calls
                if chosen == repaired.intent:
                    intent = repaired
                    state.entity_rescue = "catalog_verified_llm"

        reconciled = self.parser.reconcile_catalog_relation_cues(request.question, intent, catalog_mentions)
        if reconciled != intent:
            intent = reconciled
            state.entity_rescue = "catalog_relation_cues"

        if intent.route in {RouteName.GRAPH_QA, RouteName.CLARIFY} and intent.intent.value != "unknown":
            count_fields, field_calls = await self.parser.classify_requested_fields(
                request.question, intent.intent.value
            )
            state.llm_calls += field_calls
            requested_fields = [field for field in intent.requested_fields if field != "count"]
            requested_fields.extend(count_fields)
            intent = intent.model_copy(update={"requested_fields": requested_fields})
        return intent, parse_degraded, None

    async def _rescue_entities(
        self,
        request: ChatRequest,
        history: list[dict[str, str]],
        intent: QueryIntent,
        catalog_mentions: list[EntityMention],
        state: QueryState,
    ) -> QueryIntent:
        """Deterministic catalog rescue, paper-summary fields, and the clarify guard."""
        # --- Deterministic catalog rescue (code-owned fallback) ---------------
        # If the model committed to a concrete graph intent, prefer exact catalog names found
        # verbatim in the question (or history for an explicit pronoun). This also repairs a
        # misspelled/overlong model span and lets a resolvable follow-up leave CLARIFY. It never
        # fires for unknown/entity-free intents or invents an entity absent from the input.
        required = INTENT_REQUIRED_MENTIONS.get(intent.intent.value)
        if intent.route in {RouteName.GRAPH_QA, RouteName.CLARIFY} and required is not None:
            rescued = await self.linker.rescue_mentions(intent.intent.value, request.question, history)
            if len(rescued) >= required[1]:
                intent = intent.model_copy(
                    update={"entities": rescued, "route": RouteName.GRAPH_QA, "missing_fields": []}
                )
                state.entity_rescue = state.entity_rescue or "catalog"
                if not catalog_mentions:
                    # The question itself names nobody, so the rescue came from history. Follow-up
                    # questions carry the relationship in words like "đồng tác giả", which a 0.6B
                    # model often mis-maps on first parse; give the LLM one focused verification
                    # turn against the recovered catalog entities (same contract as the pre-link
                    # repair pass — the model decides, code only supplies trusted mentions).
                    repaired, repair_calls = await self.parser.repair_with_catalog_context(
                        request.question, history, intent, rescued
                    )
                    state.llm_calls += repair_calls
                    if repaired is not None:
                        intent = repaired
                        state.entity_rescue = "catalog_verified_llm"
                    reconciled = self.parser.reconcile_catalog_relation_cues(
                        request.question, intent, rescued
                    )
                    if reconciled != intent:
                        intent = reconciled
                        state.entity_rescue = "catalog_relation_cues"

        if intent.intent == IntentName.PAPER_SUMMARY:
            normalized_question = grounding_form(request.question)
            requested_fields = list(intent.requested_fields)
            for field, markers in (
                ("methods", ("phuong phap", "method", "ky thuat")),
                ("datasets", ("bo du lieu", "dataset")),
                ("tasks", ("bai toan", "task")),
            ):
                if any(marker in normalized_question for marker in markers):
                    requested_fields.append(field)
            intent = intent.model_copy(update={"requested_fields": list(dict.fromkeys(requested_fields))})

        # An entity-bearing intent whose question names nobody is a clarification, not a lookup
        # failure: `not_found` must mean a concrete name was given but is absent from the catalog.
        # After grounding dropped hallucinated spans and the catalog rescue found nothing, only
        # pronoun-style references (or nothing) remain — ask the user for the missing name.
        if intent.route == RouteName.GRAPH_QA and required is not None:
            named_mentions = [
                mention for mention in intent.entities if not is_pronoun_reference(mention.text)
            ]
            if not named_mentions:
                intent = intent.model_copy(
                    update={
                        "route": RouteName.CLARIFY,
                        "entities": [],
                        "missing_fields": [f"{required[0].casefold()}_reference"],
                    }
                )
        return intent
