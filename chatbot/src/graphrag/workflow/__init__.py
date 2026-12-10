"""Bounded graph-only RAG coordinator with live event streaming.

`run_events` is the single execution path: it yields (event_name, data) tuples *while* the
retrieval loop runs, so the SSE endpoint streams real progress. `run` consumes the same
generator and returns the final ChatResponse, keeping non-stream and stream semantics equal.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

from graphrag.answer import GroundedAnswer, GroundedAnswerGenerator
from graphrag.concept_linking import CONCEPT_INTENTS, ConceptLinker, concept_note
from graphrag.corpus_overview import (
    AuthorCommunity,
    GlobalFocus,
    GlobalQuestion,
    build_overview,
    compose_overview_answer,
    detect_global_question,
    detect_global_scope,
    overview_facts,
    papers_from_rows,
    scope_papers,
)
from graphrag.entity_linking import INTENT_REQUIRED_MENTIONS, EntityLinker, is_pronoun_reference
from graphrag.evidence import EvidenceNormalizer, build_citations
from graphrag.graph.base import GraphRepository
from graphrag.hybrid import (
    HybridResult,
    HybridRetriever,
    compose_hybrid_answer,
    compose_hybrid_supplement,
)
from graphrag.intent_parser import (
    GRAPH_RELATION_MARKERS,
    IntentParser,
    grounding_form,
    mentions_graph_vocabulary,
)
from graphrag.memory import MemoryCommand, MemoryManager
from graphrag.models import (
    CandidateEntity,
    ChatRequest,
    ChatResponse,
    EntityMention,
    IntentName,
    LinkedEntity,
    NextDecision,
    QueryIntent,
    QueryState,
    QueryStep,
    RouteName,
    TraceStep,
)
from graphrag.multi_hop import (
    MultiHopPlan,
    catalog_id_mentions,
    compose_outcome,
    detect_multi_hop,
    run_plan,
)
from graphrag.next_step import NextStepDecider
from graphrag.planner import EXPECTED_FIELDS, Planner
from graphrag.settings import Settings
from graphrag.sufficiency import hard_stop_reason
from graphrag.workflow.core import (
    GraphRAGWorkflow,
)
from graphrag.workflow.global_flow import (
    GlobalConceptMixin,
)
from graphrag.workflow.graph_events import (
    GraphEventsMixin,
)
from graphrag.workflow.hybrid_flow import (
    HybridMixin,
)
from graphrag.workflow.markers import (
    CORPUS_PAPER_LIMIT,
    HYBRID_FALLBACK_ENTITY_TYPES,
    QUESTION_WORDS_IN_MENTION,
    RESEARCH_CONTENT_MARKERS,
    asks_open_paper_search,
    asks_research_content,
    mention_is_question_text,
)
from graphrag.workflow.multihop_flow import (
    MultiHopMixin,
)
from graphrag.workflow.parse_flow import (
    ParseFlowMixin,
)
from graphrag.workflow.retrieval_flow import (
    RetrievalFlowMixin,
)

__all__ = [
    'Any',
    'AsyncIterator',
    'AuthorCommunity',
    'CONCEPT_INTENTS',
    'CORPUS_PAPER_LIMIT',
    'CandidateEntity',
    'ChatRequest',
    'ChatResponse',
    'ConceptLinker',
    'EXPECTED_FIELDS',
    'EntityLinker',
    'EntityMention',
    'EvidenceNormalizer',
    'GRAPH_RELATION_MARKERS',
    'GlobalConceptMixin',
    'GlobalFocus',
    'GlobalQuestion',
    'GraphEventsMixin',
    'GraphRAGWorkflow',
    'GraphRepository',
    'GroundedAnswer',
    'GroundedAnswerGenerator',
    'HYBRID_FALLBACK_ENTITY_TYPES',
    'HybridMixin',
    'HybridResult',
    'HybridRetriever',
    'INTENT_REQUIRED_MENTIONS',
    'IntentName',
    'IntentParser',
    'Iterator',
    'LinkedEntity',
    'MemoryCommand',
    'MemoryManager',
    'MultiHopMixin',
    'MultiHopPlan',
    'NextDecision',
    'NextStepDecider',
    'ParseFlowMixin',
    'Planner',
    'QUESTION_WORDS_IN_MENTION',
    'QueryIntent',
    'QueryState',
    'QueryStep',
    'RESEARCH_CONTENT_MARKERS',
    'RetrievalFlowMixin',
    'RouteName',
    'Settings',
    'TraceStep',
    'annotations',
    'asks_open_paper_search',
    'asks_research_content',
    'build_citations',
    'build_overview',
    'catalog_id_mentions',
    'compose_hybrid_answer',
    'compose_hybrid_supplement',
    'compose_outcome',
    'compose_overview_answer',
    'concept_note',
    'detect_global_question',
    'detect_global_scope',
    'detect_multi_hop',
    'grounding_form',
    'hard_stop_reason',
    'is_pronoun_reference',
    'mention_is_question_text',
    'mentions_graph_vocabulary',
    'overview_facts',
    'papers_from_rows',
    'scope_papers',
    'run_plan',
    'time',
]
