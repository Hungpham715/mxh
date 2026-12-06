"""Validated contracts shared by parsing, retrieval, generation, and the API."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class IntentName(StrEnum):
    AUTHOR_PAPERS = "author_papers"
    COAUTHORS = "coauthors"
    SHARED_PAPERS = "shared_papers"
    AUTHOR_AFFILIATIONS = "author_affiliations"
    COAUTHOR_AFFILIATIONS = "coauthor_affiliations"
    PAPER_AUTHORS = "paper_authors"
    PAPER_SUMMARY = "paper_summary"
    TOPIC_PAPERS = "topic_papers"
    PAPER_VENUE = "paper_venue"
    PAPER_CITATIONS = "paper_citations"
    ORG_COLLABORATIONS = "org_collaborations"
    AUTHOR_PATH = "author_path"
    NETWORK_TOP = "network_top"
    PAPER_METHODS = "paper_methods"
    METHOD_PAPERS = "method_papers"
    PAPER_DATASETS = "paper_datasets"
    DATASET_PAPERS = "dataset_papers"
    PAPER_TASKS = "paper_tasks"
    TASK_PAPERS = "task_papers"
    METHOD_TRENDS = "method_trends"
    UNKNOWN = "unknown"


class RouteName(StrEnum):
    GRAPH_QA = "graph_qa"
    CHAT_HISTORY = "chat_history"
    CLARIFY = "clarify"
    OUT_OF_SCOPE = "out_of_scope"


class QueryAction(StrEnum):
    AUTHOR_PAPERS = "author_papers"
    COAUTHORS = "coauthors"
    SHARED_PAPERS = "shared_papers"
    AUTHOR_AFFILIATIONS = "author_affiliations"
    COAUTHOR_AFFILIATIONS = "coauthor_affiliations"
    PAPER_AUTHORS = "paper_authors"
    PAPER_SUMMARY = "paper_summary"
    TOPIC_PAPERS = "topic_papers"
    PAPER_VENUE = "paper_venue"
    PAPER_CITATIONS = "paper_citations"
    ORG_COLLABORATIONS = "org_collaborations"
    AUTHOR_PATH = "author_path"
    NETWORK_TOP = "network_top"
    PAPER_METHODS = "paper_methods"
    METHOD_PAPERS = "method_papers"
    PAPER_DATASETS = "paper_datasets"
    DATASET_PAPERS = "dataset_papers"
    PAPER_TASKS = "paper_tasks"
    TASK_PAPERS = "task_papers"
    METHOD_TRENDS = "method_trends"


ENTITY_LABELS = (
    "Author",
    "Paper",
    "Institution",
    "Venue",
    "Topic",
    "Method",
    "Dataset",
    "Task",
    "Unknown",
)


class EntityMention(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=300)
    type: Literal[
        "Author", "Paper", "Institution", "Venue", "Topic", "Method", "Dataset", "Task", "Unknown"
    ] = "Unknown"

    @field_validator("type", mode="before")
    @classmethod
    def normalize_type_case(cls, value: Any) -> Any:
        # Small models often emit "author"/"unknown"; accept any casing of a valid label.
        # An out-of-vocabulary label (observed: "number") is coerced to "Unknown" so one odd
        # type cannot fail the whole intent parse; the mention text stays available for linking.
        if isinstance(value, str):
            for allowed in ENTITY_LABELS:
                if value.casefold() == allowed.casefold():
                    return allowed
            return "Unknown"
        return value


class QueryFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    year_from: int | None = Field(default=None, ge=1900, le=2100)
    year_to: int | None = Field(default=None, ge=1900, le=2100)
    topic_id: str | None = None
    citation_direction: Literal["outgoing", "incoming", "both"] = "both"

    @model_validator(mode="after")
    def validate_years(self) -> QueryFilters:
        if self.year_from and self.year_to and self.year_from > self.year_to:
            raise ValueError("year_from cannot be greater than year_to")
        return self


class QueryIntent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    route: RouteName = RouteName.GRAPH_QA
    intent: IntentName
    entities: list[EntityMention] = Field(default_factory=list, max_length=5)
    filters: QueryFilters = Field(default_factory=QueryFilters)
    requested_fields: list[str] = Field(default_factory=list, max_length=20)
    missing_fields: list[str] = Field(default_factory=list, max_length=10)
    history_refs: list[str] = Field(default_factory=list, max_length=10)
    unsupported: bool = False
    parse_source: Literal["llm", "rules_fallback", "direct_fixture"] = "llm"

    @field_validator("route", "intent", mode="before")
    @classmethod
    def normalize_enum_case(cls, value: Any) -> Any:
        # Accept any casing from small models; Pydantic still rejects unknown values.
        if isinstance(value, str):
            lowered = value.casefold()
            for enum_cls in (RouteName, IntentName):
                for member in enum_cls:
                    if lowered == member.value.casefold():
                        return member.value
        return value

    @field_validator("entities", mode="before")
    @classmethod
    def drop_textless_entity_entries(cls, value: Any) -> Any:
        # Small models sometimes append a malformed entry (observed: a bare
        # {"year_from":2024,"year_to":2025} filter object) to the entities list. Drop dict
        # items without usable mention text so one malformed entry cannot fail the whole
        # intent parse; every valid mention and all other fields are preserved untouched.
        if not isinstance(value, list):
            return value
        kept = []
        for item in value:
            if isinstance(item, dict):
                text = item.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
            kept.append(item)
        return kept
