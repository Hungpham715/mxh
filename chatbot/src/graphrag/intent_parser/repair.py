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

from graphrag.intent_parser.markers import (
    INTENT_DESCRIPTIONS,
    INTENT_ENTITY_REQUIREMENTS,
    QUANTITY_QUESTION_MARKERS,
)
from graphrag.llm.prompts import (
    CATALOG_INTENT_VERIFY_SYSTEM,
    RELATION_TIE_BREAK_SYSTEM,
    REQUESTED_FIELDS_SYSTEM,
    ROUTE_VERIFY_SYSTEM,
)
from graphrag.models import EntityMention, IntentName, QueryIntent, RouteName


class RepairMixin:

    async def repair_with_catalog_context(
        self,
        question: str,
        history: list[dict[str, str]],
        previous: QueryIntent,
        catalog_mentions: list[EntityMention],
    ) -> tuple[QueryIntent | None, int]:
        """Ask the LLM once to verify a parse using exact catalog entities.

        The model still decides semantics. Code only supplies server-derived entity names/types
        and accepts a graph intent when its required entity contract can be satisfied entirely
        from those exact catalog mentions. This focused pass is also useful when the first parse
        chose the wrong relationship between intents that require the same entity type.
        """
        candidates = [mention.model_dump(mode="json") for mention in catalog_mentions]
        allowed: list[IntentName] = []
        for intent_name, (label, count) in INTENT_ENTITY_REQUIREMENTS.items():
            if sum(mention.type == label for mention in catalog_mentions) >= count:
                allowed.append(intent_name)
        if not allowed:
            return None, 0
        # The model may keep the original refusal when a catalog name is only incidental
        # (for example, a weather question mentioning a university).
        allowed.append(IntentName.UNKNOWN)
        options = {intent_name.value: INTENT_DESCRIPTIONS[intent_name] for intent_name in allowed}
        previous_required = INTENT_ENTITY_REQUIREMENTS.get(previous.intent)
        previous_contract_is_satisfied = False
        if previous_required is not None:
            previous_label, previous_count = previous_required
            previous_contract_is_satisfied = (
                sum(mention.type == previous_label for mention in catalog_mentions) >= previous_count
            )
        prior_context = (
            f"PRIOR_INTENT_TO_VERIFY={previous.intent.value}"
            if previous_contract_is_satisfied
            else f"INVALID_PRIOR_INTENT_DO_NOT_USE={previous.intent.value}"
        )
        messages = [
            {
                "role": "system",
                "content": CATALOG_INTENT_VERIFY_SYSTEM,
            },
            {
                "role": "user",
                "content": (
                    f"QUESTION={json.dumps(question, ensure_ascii=False)}\n"
                    f"HISTORY={json.dumps(history, ensure_ascii=False)}\n"
                    f"CATALOG_ENTITIES={json.dumps(candidates, ensure_ascii=False)}\n"
                    f"ALLOWED_INTENTS={json.dumps(options, ensure_ascii=False)}\n"
                    f"{prior_context}\n"
                    "Choose by relationship direction: an author's institutions are "
                    "author_affiliations; an institution's partner institutions are "
                    "org_collaborations; authors of a paper are paper_authors; papers of an "
                    "author are author_papers; people who wrote with an author are coauthors; "
                    "institutions of those people are coauthor_affiliations; a connecting chain "
                    "between two authors is author_path, while their joint papers are "
                    "shared_papers. Return only the JSON object."
                ),
            },
        ]
        for attempt in range(2):
            response = await self.provider.generate(
                messages,
                temperature=0,
                max_tokens=80,
                json_mode=True,
            )
            try:
                payload = json.loads(response.content)
                chosen = IntentName(str(payload["intent"]).casefold())
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                chosen = None

            if chosen == IntentName.UNKNOWN:
                return None, attempt + 1
            required = INTENT_ENTITY_REQUIREMENTS.get(chosen) if chosen is not None else None
            valid_choice = chosen in allowed and required is not None
            if valid_choice and required is not None:
                # A focused verification pass may refine a one-entity parse into a two-entity
                # relation, but it must not discard a catalog-satisfied entity from an already
                # valid two-entity parse. This is an arity contract, not keyword routing.
                if (
                    previous_required is not None
                    and previous_contract_is_satisfied
                    and required[1] < previous_count
                ):
                    return previous, attempt + 1
                label, count = required
                trusted = [mention for mention in catalog_mentions if mention.type == label]
                if len(trusted) >= count:
                    return (
                        previous.model_copy(
                            update={
                                "intent": chosen,
                                "entities": trusted[:count],
                                "route": RouteName.GRAPH_QA,
                                "missing_fields": [],
                                "unsupported": False,
                            }
                        ),
                        attempt + 1,
                    )
            if attempt == 0:
                messages.extend(
                    [
                        {"role": "assistant", "content": response.content},
                        {
                            "role": "user",
                            "content": (
                                "That choice violates ALLOWED_INTENTS or its catalog entity "
                                "contract. Re-evaluate once and return exactly one allowed intent."
                            ),
                        },
                    ]
                )
        return None, 2

    async def verify_route_without_catalog(
        self,
        question: str,
        history: list[dict[str, str]],
        previous: QueryIntent,
    ) -> tuple[RouteName | None, int]:
        """Ask the model to re-check a weak entityless/Unknown route once.

        This is deliberately semantic rather than a keyword classifier. It runs only when the
        server found no exact catalog name and the first parse cannot support a concrete lookup.
        Invalid output preserves the original route.
        """
        payload = {
            "question": question,
            "history": history,
            "previous_route": previous.route.value,
            "previous_intent": previous.intent.value,
            "previous_entities": [entity.model_dump(mode="json") for entity in previous.entities],
        }
        response = await self.provider.generate(
            [
                {"role": "system", "content": ROUTE_VERIFY_SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0,
            max_tokens=80,
            json_mode=True,
        )
        try:
            raw = json.loads(response.content)
            route = RouteName(str(raw["route"]).casefold())
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None, 1
        return route, 1

    async def choose_between_intents(
        self,
        question: str,
        first: IntentName,
        candidate: IntentName,
    ) -> tuple[IntentName, int]:
        """Let the LLM arbitrate a same-contract semantic disagreement once."""
        descriptions = {intent_name: INTENT_DESCRIPTIONS[intent_name] for intent_name in (first, candidate)}
        messages = [
            {
                "role": "system",
                "content": RELATION_TIE_BREAK_SYSTEM,
            },
            {
                "role": "user",
                "content": (
                    f"QUESTION={json.dumps(question, ensure_ascii=False)}\n"
                    f"A={first.value}: {descriptions[first]}\n"
                    f"B={candidate.value}: {descriptions[candidate]}"
                ),
            },
        ]
        try:
            response = await self.provider.generate(
                messages,
                temperature=0,
                max_tokens=30,
                json_mode=True,
            )
            choice = json.loads(response.content).get("choice")
        except (json.JSONDecodeError, TypeError, ValueError):
            return first, 1
        return (candidate if choice == "B" else first), 1

    async def classify_requested_fields(
        self, question: str, intent_name: str | None = None
    ) -> tuple[list[str], int]:
        """Use a separate narrow LLM decision for extra fields plus a strict count contract.

        Keeping this out of the relationship classifier avoids small-model label anchoring. Any
        malformed or uncertain response safely defaults to values, never an invented count.
        An explicit quantity interrogative from QUANTITY_QUESTION_MARKERS is decided in code
        without an LLM call: it is the same closed list the ANSWER_MODE_SYSTEM prompt defines
        as quantity, and the count itself always comes from the database result set.
        """
        normalized = question.casefold()
        fields = ["count"] if any(marker in normalized for marker in QUANTITY_QUESTION_MARKERS) else []
        # "affiliations" is the only extra semantic field this classifier can add and it is
        # only meaningful when the primary query is author_papers. Avoid an unnecessary model
        # call for paths, coauthors, venues, etc.; this does not decide their route or intent.
        if intent_name != "author_papers":
            return fields, 0
        try:
            response = await self.provider.generate(
                [
                    {"role": "system", "content": REQUESTED_FIELDS_SYSTEM},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"intent": intent_name or "unknown", "question": question},
                            ensure_ascii=False,
                        ),
                    },
                ],
                temperature=0,
                max_tokens=60,
                json_mode=True,
            )
            payload = json.loads(response.content)
        except (json.JSONDecodeError, TypeError, ValueError):
            return fields, 1
        requested = payload.get("fields")
        if isinstance(requested, list) and "affiliations" in requested:
            fields.append("affiliations")
        return list(dict.fromkeys(fields)), 1
