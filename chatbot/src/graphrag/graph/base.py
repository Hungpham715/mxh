"""Repository boundary for graph query execution and entity catalogs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from graphrag.models import QueryStep


@dataclass(frozen=True)
class EntityRecord:
    id: str
    label: str
    name: str
    identity_status: str | None = None


@dataclass(frozen=True)
class GraphQueryResult:
    records: list[dict[str, Any]]
    truncated: bool = False


class GraphRepository(Protocol):
    name: str

    async def entity_catalog(self, *, force_refresh: bool = False) -> list[EntityRecord]: ...

    async def execute(self, step: QueryStep) -> GraphQueryResult: ...

    async def search_chunks(
        self, query_vector: list[float], fulltext_query: str | None, k: int
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]: ...

    async def vector_chunks(self, query_vector: list[float], k: int) -> list[dict[str, Any]]: ...

    async def fulltext_chunks(
        self, query_vector: list[float], fulltext_query: str, k: int
    ) -> list[dict[str, Any]]: ...

    async def hybrid_candidates(
        self, query_vector: list[float], fulltext_query: str | None, k: int
    ) -> list[dict[str, Any]]: ...

    async def paper_metadata(self, paper_ids: list[str]) -> list[dict[str, Any]]: ...

    async def paper_concept_edges(
        self, paper_ids: list[str], per_paper_limit: int = ...
    ) -> list[dict[str, Any]]: ...

    async def seed_papers(self, query_vector: list[float], k: int) -> list[dict[str, Any]]: ...

    async def paper_concepts(self, paper_ids: list[str]) -> list[dict[str, Any]]: ...

    async def execute_hop(
        self, hop_name: str, from_ids: list[str], paper_ids: list[str] | None, limit: int
    ) -> GraphQueryResult: ...

    async def corpus_papers(self, limit: int) -> GraphQueryResult: ...

    async def health(self) -> tuple[bool, str]: ...

    async def preview(self) -> dict[str, Any]: ...

    async def close(self) -> None: ...
