"""Neo4j repository that executes only the reviewed read-only catalog."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from graphrag.cypher_templates import (
    CONCEPT_TEMPLATES,
    GLOBAL_TEMPLATES,
    HOP_TEMPLATES,
    HYBRID_TEMPLATES,
    PAPER_CONCEPT_EDGES_PER_PAPER,
    SEARCH_TEMPLATES,
    get_template,
)
from graphrag.graph.base import EntityRecord, GraphQueryResult
from graphrag.models import QueryStep


class Neo4jReadOnlyRepository:
    name = "neo4j"

    def __init__(
        self,
        uri: str,
        username: str,
        password: str,
        database: str,
        scope_id: str,
        enrichment_scope_id: str,
        cache_ttl_seconds: int,
        timeout_seconds: float,
        vector_scope_id: str = "nlpgraph-vec-v1",
    ) -> None:
        try:
            import neo4j
            from neo4j import AsyncGraphDatabase
        except ImportError as error:
            raise RuntimeError("Install the Neo4j driver with `uv sync`") from error
        self._neo4j = neo4j
        self.driver = AsyncGraphDatabase.driver(uri, auth=(username, password), connection_timeout=30)
        self.database = database
        self.scope_id = scope_id
        self.enrichment_scope_id = enrichment_scope_id
        self.vector_scope_id = vector_scope_id
        self.cache_ttl_seconds = cache_ttl_seconds
        self.timeout_seconds = timeout_seconds
        self._catalog: list[EntityRecord] = []
        self._catalog_loaded_at = 0.0
        self._catalog_lock = asyncio.Lock()

    async def entity_catalog(self, *, force_refresh: bool = False) -> list[EntityRecord]:
        is_fresh = time.monotonic() - self._catalog_loaded_at < self.cache_ttl_seconds
        if self._catalog and is_fresh and not force_refresh:
            return list(self._catalog)

        async with self._catalog_lock:
            is_fresh = time.monotonic() - self._catalog_loaded_at < self.cache_ttl_seconds
            if self._catalog and is_fresh and not force_refresh:
                return list(self._catalog)
            query = """
            MATCH (n) WHERE
              (n.scope_id = $scope
                AND any(label IN labels(n) WHERE label IN ['Author','Paper','Institution','Venue','Topic']))
              OR (n.scope_id = $enrichment_scope
                AND any(label IN labels(n) WHERE label IN ['Method','Dataset','Task']))
            RETURN n.id AS id, labels(n)[0] AS label,
              coalesce(n.name, n.title, n.id) AS name, n.identity_status AS identity_status
            ORDER BY label, name, id
            """
            records = await self._read(
                query,
                {"scope": self.scope_id, "enrichment_scope": self.enrichment_scope_id},
            )
            self._catalog = [
                EntityRecord(
                    id=str(record["id"]),
                    label=str(record["label"]),
                    name=str(record["name"]),
                    identity_status=record.get("identity_status"),
                )
                for record in records
            ]
            self._catalog_loaded_at = time.monotonic()
            return list(self._catalog)

    async def execute(self, step: QueryStep) -> GraphQueryResult:
        template = get_template(step.action)
        missing = template.required_params - step.params.keys()
        if missing:
            raise ValueError(f"missing parameters for {step.action}: {sorted(missing)}")
        # Fetch limit+1 rows so truncation is detected exactly (a full page does not
        # necessarily mean more rows exist).
        page = min(step.limit, 100)
        params = {
            **step.params,
            "scope": self.scope_id,
            "enrichment_scope": self.enrichment_scope_id,
            "limit": page + 1,
            "year_from": step.params.get("year_from"),
            "year_to": step.params.get("year_to"),
            "direction": step.params.get("direction", "both"),
        }
        records = await self._read(template.cypher, params)
        truncated = len(records) > page
        return GraphQueryResult(records=records[:page], truncated=truncated)

    async def search_chunks(
        self, query_vector: list[float], fulltext_query: str | None, k: int
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Vector and keyword candidate chunks, each expanded through the graph (read-only)."""
        vector_rows = await self.vector_chunks(query_vector, k)
        fulltext_rows: list[dict[str, Any]] = []
        if fulltext_query:
            fulltext_rows = await self.fulltext_chunks(query_vector, fulltext_query, k)
        return vector_rows, fulltext_rows

    def _search_params(self, query_vector: list[float], k: int) -> dict[str, Any]:
        return {
            "scope": self.scope_id,
            "vector_scope": self.vector_scope_id,
            "query_vector": query_vector,
            "k": k,
            "limit": k,
        }

    async def vector_chunks(self, query_vector: list[float], k: int) -> list[dict[str, Any]]:
        """k nearest abstract chunks from the vector index, with paper metadata."""
        params = self._search_params(query_vector, k)
        return await self._read(SEARCH_TEMPLATES["vector_chunks"].cypher, params)

    async def fulltext_chunks(
        self, query_vector: list[float], fulltext_query: str, k: int
    ) -> list[dict[str, Any]]:
        """Top k keyword chunks from the full-text index; cosine is computed for reranking."""
        params = {**self._search_params(query_vector, k), "fulltext_query": fulltext_query}
        return await self._read(SEARCH_TEMPLATES["fulltext_chunks"].cypher, params)

    async def hybrid_candidates(
        self, query_vector: list[float], fulltext_query: str | None, k: int
    ) -> list[dict[str, Any]]:
        """Vector and (when fulltext_query is given) full-text candidates in ONE read query.

        Each row has `source` ("vector" / "fulltext"), the raw index score and the paper title.
        Metadata is read later, for the ranked top papers only (`paper_metadata`).
        """
        params = self._search_params(query_vector, k)
        if fulltext_query is None:
            return await self._read(HYBRID_TEMPLATES["hybrid_vector_candidates"].cypher, params)
        params["fulltext_query"] = fulltext_query
        return await self._read(HYBRID_TEMPLATES["hybrid_candidates"].cypher, params)

    async def paper_metadata(self, paper_ids: list[str]) -> list[dict[str, Any]]:
        """Year, url, venue and first 3 authors of the given papers (the ranked hybrid hits)."""
        if not paper_ids:
            return []
        params = {"scope": self.scope_id, "paper_ids": paper_ids}
        return await self._read(HYBRID_TEMPLATES["hybrid_paper_metadata"].cypher, params)

    async def seed_papers(self, query_vector: list[float], k: int) -> list[dict[str, Any]]:
        """Papers owning the k nearest abstract chunks, best chunk similarity per paper."""
        params = {
            "scope": self.scope_id,
            "vector_scope": self.vector_scope_id,
            "query_vector": query_vector,
            "k": k,
            "limit": k,
        }
        return await self._read(CONCEPT_TEMPLATES["seed_papers"].cypher, params)

    async def paper_concepts(self, paper_ids: list[str]) -> list[dict[str, Any]]:
        """Task/Method/Dataset/Topic nodes of the given papers, with each node's paper count."""
        if not paper_ids:
            return []
        params = {
            "scope": self.scope_id,
            "enrichment_scope": self.enrichment_scope_id,
            "paper_ids": paper_ids,
        }
        return await self._read(CONCEPT_TEMPLATES["seed_paper_concepts"].cypher, params)

    async def paper_concept_edges(
        self, paper_ids: list[str], per_paper_limit: int = PAPER_CONCEPT_EDGES_PER_PAPER
    ) -> list[dict[str, Any]]:
        """One row per Paper -> Task/Method/Dataset/Topic edge, with confidence and evidence;
        at most `per_paper_limit` edges per paper."""
        if not paper_ids:
            return []
        params = {
            "scope": self.scope_id,
            "enrichment_scope": self.enrichment_scope_id,
            "paper_ids": paper_ids,
            # Cap per paper (enforced in the template); real papers have a handful of edges each.
            "per_paper_limit": per_paper_limit,
        }
        return await self._read(CONCEPT_TEMPLATES["hybrid_paper_concepts"].cypher, params)

    async def execute_hop(
        self, hop_name: str, from_ids: list[str], paper_ids: list[str] | None, limit: int
    ) -> GraphQueryResult:
        """Run one multi-hop step (a reviewed read-only template) over a list of node ids.

        `paper_ids` optionally restricts edges evidenced on papers (author -> institution).
        Fetches limit+1 rows so truncation is reported exactly.
        """
        template = HOP_TEMPLATES[hop_name]
        params = {
            "from_ids": from_ids,
            "paper_ids": paper_ids,
            "scope": self.scope_id,
            "enrichment_scope": self.enrichment_scope_id,
            "limit": limit + 1,
        }
        records = await self._read(template.cypher, params)
        truncated = len(records) > limit
        return GraphQueryResult(records=records[:limit], truncated=truncated)

    async def corpus_papers(self, limit: int) -> GraphQueryResult:
        """Every paper in scope with its labels and author ids (global questions).

        Fetches limit+1 rows so a corpus larger than the cap is reported as truncated.
        """
        params = {
            "scope": self.scope_id,
            "enrichment_scope": self.enrichment_scope_id,
            "limit": limit + 1,
        }
        records = await self._read(GLOBAL_TEMPLATES["corpus_papers"].cypher, params)
        truncated = len(records) > limit
        return GraphQueryResult(records=records[:limit], truncated=truncated)

    async def _read(self, query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        @self._neo4j.unit_of_work(timeout=self.timeout_seconds, metadata={"app": "mxh-graphrag"})
        async def run_query(transaction: Any) -> list[dict[str, Any]]:
            result = await transaction.run(query, params)
            return [dict(record) async for record in result]

        async with self.driver.session(
            database=self.database,
            default_access_mode=self._neo4j.READ_ACCESS,
        ) as session:
            return await session.execute_read(run_query)

    async def health(self) -> tuple[bool, str]:
        try:
            await self.driver.verify_connectivity()
            records = await self._read(
                "MATCH (n) WHERE n.scope_id = $scope RETURN count(n) AS count",
                {"scope": self.scope_id},
            )
        except Exception as error:
            return False, f"Neo4j unavailable: {type(error).__name__}"
        count = records[0]["count"] if records else 0
        return True, f"connected; {count} nodes in scope"

    async def preview(self) -> dict[str, Any]:
        label_rows = await self._read(
            "MATCH (n) WHERE n.scope_id = $scope "
            "UNWIND labels(n) AS label "
            "RETURN label, count(*) AS count ORDER BY label",
            {"scope": self.scope_id},
        )
        relation_rows = await self._read(
            "MATCH ()-[r]->() WHERE r.scope_id = $scope "
            "RETURN type(r) AS type, count(*) AS count ORDER BY type",
            {"scope": self.scope_id},
        )
        return {
            "nodes": {row["label"]: row["count"] for row in label_rows},
            "relationships": {row["type"]: row["count"] for row in relation_rows},
            "scope_id": self.scope_id,
            "enrichment_scope_id": self.enrichment_scope_id,
        }

    async def close(self) -> None:
        await self.driver.close()
