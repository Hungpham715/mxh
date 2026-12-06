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
import unicodedata

from pydantic import ValidationError

from graphrag.intent_parser.core import (
    IntentParser,
)
from graphrag.intent_parser.markers import (
    CHAT_HISTORY_MARKERS,
    ENTITY_FREE_INTENTS,
    GRAPH_RELATION_MARKERS,
    INTENT_DESCRIPTIONS,
    INTENT_ENTITY_REQUIREMENTS,
    OUT_OF_SCOPE_MARKERS,
    QUANTITY_QUESTION_MARKERS,
    RANKING_MARKERS,
    grounding_form,
    mentions_graph_vocabulary,
)
from graphrag.intent_parser.relations import (
    RelationsMixin,
)
from graphrag.intent_parser.repair import (
    RepairMixin,
)
from graphrag.llm.base import LLMProvider
from graphrag.llm.prompts import (
    CATALOG_INTENT_VERIFY_SYSTEM,
    RELATION_TIE_BREAK_SYSTEM,
    REQUESTED_FIELDS_SYSTEM,
    ROUTE_PARSE_SYSTEM,
    ROUTE_VERIFY_SYSTEM,
    build_parse_user,
)
from graphrag.models import EntityMention, IntentName, QueryFilters, QueryIntent, RouteName

__all__ = [
    'CATALOG_INTENT_VERIFY_SYSTEM',
    'CHAT_HISTORY_MARKERS',
    'ENTITY_FREE_INTENTS',
    'EntityMention',
    'GRAPH_RELATION_MARKERS',
    'INTENT_DESCRIPTIONS',
    'INTENT_ENTITY_REQUIREMENTS',
    'IntentName',
    'IntentParser',
    'LLMProvider',
    'OUT_OF_SCOPE_MARKERS',
    'QUANTITY_QUESTION_MARKERS',
    'QueryFilters',
    'QueryIntent',
    'RANKING_MARKERS',
    'RELATION_TIE_BREAK_SYSTEM',
    'REQUESTED_FIELDS_SYSTEM',
    'ROUTE_PARSE_SYSTEM',
    'ROUTE_VERIFY_SYSTEM',
    'RelationsMixin',
    'RepairMixin',
    'RouteName',
    'ValidationError',
    'annotations',
    'build_parse_user',
    'grounding_form',
    'json',
    'mentions_graph_vocabulary',
    're',
    'unicodedata',
]
