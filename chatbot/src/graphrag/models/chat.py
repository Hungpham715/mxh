"""Validated contracts shared by parsing, retrieval, generation, and the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from graphrag.models.graph import CandidateEntity, Citation, LinkedEntity, TraceStep
from graphrag.models.intents import EntityMention, RouteName


class HistoryMessage(BaseModel):
    """One validated conversation turn; `system` role is rejected to block spoofing."""

    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    # With a session id the server keeps the conversation (short-term memory + summary).
    session_id: str | None = Field(default=None, max_length=100)
    # Anonymous id for long-term (semantic) memory across sessions. Not an auth token.
    user_id: str | None = Field(default=None, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")
    history: list[HistoryMessage] = Field(default_factory=list, max_length=12)
    page_size: int = Field(default=100, ge=1, le=100)
    debug: bool = False


class MemoryInfo(BaseModel):
    """What memory did for one turn; lets tests and the UI see memory without a debug trace."""

    session_messages: int = Field(default=0, ge=0)
    summary_used: bool = False
    facts_used: int = Field(default=0, ge=0)
    summary_updated: bool = False
    facts_saved: int = Field(default=0, ge=0)


class AnswerGraphNode(BaseModel):
    id: str
    name: str
    label: str


class AnswerGraphEdge(BaseModel):
    id: str
    source: str
    target: str
    predicate: str
    paper_ids: list[str] = Field(default_factory=list)


class AnswerGraph(BaseModel):
    nodes: list[AnswerGraphNode] = Field(default_factory=list)
    edges: list[AnswerGraphEdge] = Field(default_factory=list)
    truncated: bool = False


class ChatResponse(BaseModel):
    answer: str
    # Server-owned canonical answer values embedded verbatim in `answer`. Evaluation scores
    # factual content on these values, independent of the natural-language wrapper.
    answer_values: list[str] = Field(default_factory=list)
    status: Literal["answered", "partial", "not_found", "ambiguous", "clarify", "out_of_scope", "error"]
    complete: bool
    iterations_used: int = Field(ge=0, le=5)
    stop_reason: str
    sources: list[Citation] = Field(default_factory=list)
    facts_count: int = Field(ge=0)
    answer_graph: AnswerGraph = Field(default_factory=AnswerGraph)
    truncated: bool = False
    route: RouteName | None = None
    parsed_intent: str | None = None
    parse_source: str | None = None
    parsed_entities: list[EntityMention] = Field(default_factory=list)
    linked_entities: list[LinkedEntity] = Field(default_factory=list)
    entity_rescue: str | None = None
    # "hybrid" when the answer came from vector + keyword search over abstract chunks;
    # "graph_concept" when the graph answered after concept linking chose the node.
    retrieval_mode: Literal[
        "graph", "graph_concept", "graph_multi_hop", "graph_global", "graph_compare", "hybrid"
    ] = "graph"
    llm_calls: int = Field(default=0, ge=0)
    model: str | None = None
    trace: list[TraceStep] | None = None
    provider_info: dict[str, str] | None = None
    ambiguous_candidates: list[CandidateEntity] = Field(default_factory=list)
    watermark: str | None = None
    memory: MemoryInfo | None = None
