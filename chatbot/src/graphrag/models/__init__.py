"""Validated contracts shared by parsing, retrieval, generation, and the API."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

from graphrag.models.chat import (
    ChatRequest,
    ChatResponse,
    HistoryMessage,
    MemoryInfo,
)
from graphrag.models.graph import (
    CandidateEntity,
    Citation,
    EvidenceSpan,
    GraphFact,
    LinkedEntity,
    NextDecision,
    QueryState,
    QueryStep,
    TraceStep,
)
from graphrag.models.intents import (
    ENTITY_LABELS,
    EntityMention,
    IntentName,
    QueryAction,
    QueryFilters,
    QueryIntent,
    RouteName,
)

__all__ = [
    'Any',
    'BaseModel',
    'CandidateEntity',
    'ChatRequest',
    'ChatResponse',
    'Citation',
    'ConfigDict',
    'ENTITY_LABELS',
    'EntityMention',
    'EvidenceSpan',
    'Field',
    'GraphFact',
    'HistoryMessage',
    'HttpUrl',
    'IntentName',
    'LinkedEntity',
    'Literal',
    'MemoryInfo',
    'NextDecision',
    'QueryAction',
    'QueryFilters',
    'QueryIntent',
    'QueryState',
    'QueryStep',
    'RouteName',
    'StrEnum',
    'TraceStep',
    'annotations',
    'field_validator',
    'hashlib',
    'json',
    'model_validator',
]
