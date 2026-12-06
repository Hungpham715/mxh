"""One-retry JSON parser with a narrow deterministic fallback.

The LLM owns semantics (route/intent/entities). Two code-owned, deterministic layers sit on
top and never invent meaning:

1. `_normalize_route`: resolves *self-contradiction* in the model's own output. If the model
   emitted a concrete graph intent AND the entity mentions that intent needs (or an entity-free
   intent like network_top) yet also said route=clarify with nothing missing, the clarify label
   contradicts the rest of the same object, so we trust the concrete signal.
2. `reconcile_catalog_relation_cues`: resolves a small set of explicit natural-language
   relation contracts only after exact catalog entities and their arity are known.
3. `_rules_fallback`: a narrow net for *entity-free* routing only (conversation meta-questions,
   off-domain refusals, network-wide ranking). It never fabricates entities; entity-bearing
   questions the base model fails to extract stay failures and are reported honestly.
"""

from __future__ import annotations

import json
import re

from pydantic import ValidationError

from graphrag.intent_parser.markers import (
    CHAT_HISTORY_MARKERS,
    ENTITY_FREE_INTENTS,
    INTENT_ENTITY_REQUIREMENTS,
    OUT_OF_SCOPE_MARKERS,
    RANKING_MARKERS,
    grounding_form,
)
from graphrag.intent_parser.relations import RelationsMixin
from graphrag.intent_parser.repair import RepairMixin
from graphrag.llm.base import LLMProvider
from graphrag.llm.prompts import (
    ROUTE_PARSE_SYSTEM,
    build_parse_user,
)
from graphrag.models import EntityMention, IntentName, QueryFilters, QueryIntent, RouteName


class IntentParser(RepairMixin, RelationsMixin):
    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    async def parse(
        self, question: str, history: list[dict[str, str]] | None = None
    ) -> tuple[QueryIntent, int]:
        history = history or []
        messages = [
            {"role": "system", "content": ROUTE_PARSE_SYSTEM},
            {"role": "user", "content": build_parse_user(question, history)},
        ]
        last_error: Exception | None = None
        for attempt in range(2):
            if attempt == 1:
                messages.append(
                    {"role": "user", "content": "Your prior output was invalid. Return only valid JSON."}
                )
            response = await self.provider.generate(
                messages,
                temperature=0,
                max_tokens=500,
                json_mode=True,
            )
            try:
                payload = json.loads(response.content)
                intent = QueryIntent.model_validate(payload)
                # Drop hallucinated/translated spans first (deterministic sanitization), then
                # give the model one retry only for contract violations it can still resolve.
                intent = self._drop_ungrounded_mentions(intent, question, history)
                contract_error = self._entity_contract_error(intent) or self._clarify_contract_error(intent)
                if contract_error is not None and attempt == 0:
                    messages.extend(
                        [
                            {"role": "assistant", "content": response.content},
                            {
                                "role": "user",
                                "content": (
                                    f"Your JSON is inconsistent: {contract_error}. "
                                    "Re-evaluate the route, intent, and entity types. Return only JSON."
                                ),
                            },
                        ]
                    )
                    continue
                return self._reconcile(intent, question), attempt + 1
            except (json.JSONDecodeError, ValidationError) as error:
                last_error = error

        fallback = self._rules_fallback(question)
        if fallback is not None:
            return fallback, 2
        raise ValueError(f"model returned invalid intent JSON after one retry: {type(last_error).__name__}")

    @staticmethod
    def _entity_contract_error(intent: QueryIntent) -> str | None:
        """Explain a graph intent/entity mismatch so the model can correct itself once."""
        if intent.route != RouteName.GRAPH_QA:
            return None
        required = INTENT_ENTITY_REQUIREMENTS.get(intent.intent)
        if required is None:
            return None
        label, count = required
        matching_count = sum(entity.type in {label, "Unknown"} for entity in intent.entities)
        if matching_count >= count:
            return None
        return f"intent {intent.intent.value} requires {count} {label} entity mention(s)"

    @staticmethod
    def _clarify_contract_error(intent: QueryIntent) -> str | None:
        """A clarify route must say what is missing; an unknown-intent clarify says nothing.

        This is a schema-contract check, not semantic routing: the model still decides between
        clarify (naming the missing field) and out_of_scope on the retry.
        """
        if intent.route != RouteName.CLARIFY:
            return None
        if intent.intent != IntentName.UNKNOWN or intent.missing_fields:
            return None
        return (
            "route clarify requires missing_fields; if the question is unrelated to the "
            "academic NLP graph and to the conversation, use route out_of_scope instead"
        )

    @staticmethod
    def _ungrounded_mentions(
        intent: QueryIntent, question: str, history: list[dict[str, str]]
    ) -> list[EntityMention]:
        """Mentions whose text is not a verbatim (diacritic-insensitive) span of the input.

        The parse contract allows entities only from the question/history; Qwen 0.6B was
        observed translating spans ("tác giả đó" -> "that author") or inventing generic ones.
        """
        haystack = grounding_form(question)
        for message in history:
            haystack += " " + grounding_form(str(message.get("content", "")))
        ungrounded: list[EntityMention] = []
        for mention in intent.entities:
            needle = grounding_form(mention.text)
            if not needle or needle not in haystack:
                ungrounded.append(mention)
        return ungrounded

    @classmethod
    def _drop_ungrounded_mentions(
        cls, intent: QueryIntent, question: str, history: list[dict[str, str]]
    ) -> QueryIntent:
        ungrounded = cls._ungrounded_mentions(intent, question, history)
        if not ungrounded:
            return intent
        kept = [mention for mention in intent.entities if mention not in ungrounded]
        return intent.model_copy(update={"entities": kept})

    def _reconcile(self, intent: QueryIntent, question: str) -> QueryIntent:
        """Apply the two deterministic layers to a valid model decision."""
        intent = self._normalize_route(intent)
        normalized = question.casefold()
        asks_assistant_identity = "giới thiệu" in normalized and any(
            marker in normalized for marker in ("về mình", "bản thân bạn", "bạn là ai")
        )
        if intent.route == RouteName.CHAT_HISTORY and asks_assistant_identity:
            return QueryIntent(
                route=RouteName.OUT_OF_SCOPE,
                intent=IntentName.UNKNOWN,
                filters=intent.filters,
                unsupported=True,
                parse_source="rules_fallback",
            )
        if intent.intent == IntentName.UNKNOWN and intent.route in {
            RouteName.GRAPH_QA,
            RouteName.CLARIFY,
        }:
            fallback = self._rules_fallback(question)
            if fallback is not None:
                return fallback
        return intent

    @staticmethod
    def _normalize_route(intent: QueryIntent) -> QueryIntent:
        """Resolve a self-contradictory clarify label using the model's own concrete signals."""
        if intent.intent in ENTITY_FREE_INTENTS and intent.entities:
            # Entity-free catalog action: discard model-added generic spans such as "tác giả".
            intent = intent.model_copy(update={"entities": []})
        if intent.intent in ENTITY_FREE_INTENTS and intent.route == RouteName.OUT_OF_SCOPE:
            # A whitelisted entity-free graph intent contradicts an out-of-scope route. Trust
            # the model's more specific semantic choice and clear the unsupported flag; this
            # does not rescue unknown/off-domain questions or invent an entity.
            return intent.model_copy(update={"route": RouteName.GRAPH_QA, "unsupported": False})
        if intent.route != RouteName.CLARIFY:
            return intent
        if intent.intent == IntentName.UNKNOWN:
            return intent
        if intent.missing_fields:
            return intent
        needs_entity = intent.intent not in ENTITY_FREE_INTENTS
        has_usable_signal = (not needs_entity) or bool(intent.entities)
        if has_usable_signal:
            return intent.model_copy(update={"route": RouteName.GRAPH_QA})
        return intent

    @staticmethod
    def _rules_fallback(question: str) -> QueryIntent | None:
        normalized = question.casefold()
        base = QueryFilters()

        # Conversation meta-question -> answer from history (entity-free).
        if any(marker in normalized for marker in CHAT_HISTORY_MARKERS):
            return QueryIntent(
                route=RouteName.CHAT_HISTORY,
                intent=IntentName.UNKNOWN,
                filters=base,
                parse_source="rules_fallback",
            )

        # Off-domain -> refuse (entity-free).
        if any(marker in normalized for marker in OUT_OF_SCOPE_MARKERS):
            return QueryIntent(
                route=RouteName.OUT_OF_SCOPE,
                intent=IntentName.UNKNOWN,
                filters=base,
                unsupported=True,
                parse_source="rules_fallback",
            )

        # Network-wide ranking -> no entity to link (entity-free).
        if any(marker in normalized for marker in RANKING_MARKERS) or normalized.startswith("top "):
            return QueryIntent(
                route=RouteName.GRAPH_QA,
                intent=IntentName.NETWORK_TOP,
                filters=base,
                parse_source="rules_fallback",
            )

        # Narrow net for quoted-entity questions (only fires on malformed JSON with a clear
        # quoted name). Never fabricates an entity from free text.
        intent = IntentName.UNKNOWN
        label = "Unknown"
        if "đồng tác giả" in normalized or "coauthor" in normalized:
            intent, label = IntentName.COAUTHORS, "Author"
        elif "bài báo" in normalized or "papers" in normalized:
            intent, label = IntentName.AUTHOR_PAPERS, "Author"
        else:
            return None
        quoted = re.findall(r"[\"“](.*?)[\"”]", question)
        if not quoted:
            return None
        return QueryIntent(
            route=RouteName.GRAPH_QA,
            intent=intent,
            entities=[EntityMention(text=quoted[0], type=label)],
            filters=base,
            parse_source="rules_fallback",
        )
