"""Validated contracts shared by parsing, retrieval, generation, and the API."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

from graphrag.models.intents import QueryAction


class CandidateEntity(BaseModel):
    id: str
    label: Literal["Author", "Paper", "Institution", "Venue", "Topic", "Method", "Dataset", "Task"]
    name: str
    score: float = Field(ge=0, le=100)


class LinkedEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Literal["Author", "Paper", "Institution", "Venue", "Topic", "Method", "Dataset", "Task"]
    id: str
    name: str
    score: float = Field(ge=0, le=100)
    identity_status: str | None = None
    ambiguous_candidates: list[CandidateEntity] = Field(default_factory=list, max_length=3)

    @property
    def is_ambiguous(self) -> bool:
        return bool(self.ambiguous_candidates)


class QueryStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: QueryAction
    params: dict[str, Any]
    expected_fields: list[str]
    # Default matches ChatRequest.page_size so an omitted page size never silently truncates
    # a complete graph answer (observed: coauthor lists cut at 20 while the graph held 52).
    limit: int = Field(default=100, ge=1, le=100)
    fingerprint: str = ""

    @model_validator(mode="after")
    def build_fingerprint(self) -> QueryStep:
        canonical = json.dumps(self.params, sort_keys=True, ensure_ascii=False, default=str)
        digest = hashlib.sha256(f"{self.action}:{canonical}".encode()).hexdigest()[:16]
        self.fingerprint = digest
        return self


class GraphFact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fact_id: str
    subject_id: str
    predicate: str
    object_id: str | None = None
    value: Any | None = None
    paper_ids: list[str] = Field(default_factory=list)
    source_url: str | None = None
    year: int | None = None
    claim_type: str
    limitations: list[str] = Field(default_factory=list)
    title: str | None = None

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = HttpUrl(value)
        return str(parsed)


class EvidenceSpan(BaseModel):
    """One answer claim tied to the verbatim abstract sentence that produced its graph edge.

    `sentence` comes from the edge's `evidence_texts` (verified as a verbatim abstract substring
    by the offline extractor). `start`/`end` locate the claim inside that sentence for
    highlighting; both are None when the canonical name is not written verbatim there.
    """

    claim: str
    paper_id: str
    sentence: str
    start: int | None = None
    end: int | None = None


class Citation(BaseModel):
    paper_id: str
    title: str
    url: str
    claim_ids: list[str] = Field(default_factory=list)
    evidence: list[EvidenceSpan] = Field(default_factory=list)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        return str(HttpUrl(value))


class TraceStep(BaseModel):
    iteration: int = Field(ge=0, le=5)
    action: str
    records: int = Field(default=0, ge=0)
    new_facts: int = Field(default=0, ge=0)
    duration_ms: int = Field(default=0, ge=0)
    status: Literal["ok", "empty", "error", "infrastructure"] = "ok"
    detail: str | None = None


class QueryState(BaseModel):
    question: str
    linked_entities: list[LinkedEntity] = Field(default_factory=list)
    planned_steps: list[QueryStep] = Field(default_factory=list)
    executed: list[QueryStep] = Field(default_factory=list)
    seen_fingerprints: set[str] = Field(default_factory=set)
    facts: list[GraphFact] = Field(default_factory=list)
    goals_remaining: list[str] = Field(default_factory=list)
    iteration: int = Field(default=0, ge=0, le=5)
    max_iterations: int = Field(default=5, ge=1, le=5)
    truncated: bool = False
    stop_reason: str | None = None
    entity_rescue: str | None = None
    retrieval_mode: Literal[
        "graph", "graph_concept", "graph_multi_hop", "graph_global", "graph_compare", "hybrid"
    ] = "graph"
    # Disclosure prepended to the answer when concept linking chose the graph node.
    concept_note: str | None = None
    status: Literal[
        "running", "answered", "partial", "not_found", "ambiguous", "clarify", "out_of_scope", "error"
    ] = "running"
    sources: list[Citation] = Field(default_factory=list)
    answer: str = ""
    answer_values: list[str] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    llm_calls: int = Field(default=0, ge=0)


class NextDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sufficient: bool
    missing_goals: list[str] = Field(default_factory=list)
    next_action: QueryAction | None = None
    params: dict[str, Any] | None = None
    reason_code: Literal[
        "enough", "continue", "no_progress", "missing_entity", "limit_reached", "invalid_decision"
    ]
