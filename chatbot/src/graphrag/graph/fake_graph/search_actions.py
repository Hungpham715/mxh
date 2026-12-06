"""Search and hybrid-retrieval methods for the fake graph (one chunk per paper)."""

from __future__ import annotations

from typing import Any

from graphrag.cypher_templates import PAPER_CONCEPT_EDGES_PER_PAPER
from graphrag.embeddings import FakeEmbedder, cosine


class SearchActionsMixin:
    """Simulated vector/keyword search and concept expansion over the fake fixtures."""

    async def search_chunks(
        self, query_vector: list[float], fulltext_query: str | None, k: int
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Simulated vector + keyword search: one chunk per paper (title + abstract)."""
        embedder = FakeEmbedder()
        keywords = []
        if fulltext_query:
            keywords = [
                term.replace("\\", "").strip('"').casefold() for term in fulltext_query.split(" OR ")
            ]
        vector_rows: list[dict[str, Any]] = []
        fulltext_rows: list[dict[str, Any]] = []
        for paper_id, paper in self.papers.items():
            text = paper.get("abstract") or paper["title"]
            chunk_vector = embedder.embed_sync(f"{paper['title']}\n{text}")
            raw_cosine = cosine(query_vector, chunk_vector)
            row = {
                "chunk_id": f"chunk:{paper_id}#0",
                "paper_id": paper_id,
                "text": text,
                "title": paper["title"],
                "year": paper["year"],
                "url": paper["url"],
                "venue": self.venues.get(self.paper_venues.get(paper_id, ""), None),
                "authors": [self.authors[a]["name"] for a in self.paper_authors.get(paper_id, [])][:3],
                "author_count": len(self.paper_authors.get(paper_id, [])),
                # Same [0, 1] mapping as Neo4j vector.similarity.cosine.
                "similarity": (1.0 + raw_cosine) / 2.0,
                "retrieval_score": (1.0 + raw_cosine) / 2.0,
            }
            vector_rows.append(row)
            haystack = f"{paper['title']} {text}".casefold()
            hits = sum(1 for keyword in keywords if keyword and keyword in haystack)
            if hits:
                fulltext_rows.append({**row, "retrieval_score": float(hits)})
        vector_rows.sort(key=lambda row: (-row["retrieval_score"], row["chunk_id"]))
        fulltext_rows.sort(key=lambda row: (-row["retrieval_score"], row["chunk_id"]))
        return vector_rows[:k], fulltext_rows[:k]

    async def vector_chunks(self, query_vector: list[float], k: int) -> list[dict[str, Any]]:
        vector_rows, _ = await self.search_chunks(query_vector, None, k)
        return vector_rows

    async def fulltext_chunks(
        self, query_vector: list[float], fulltext_query: str, k: int
    ) -> list[dict[str, Any]]:
        _, fulltext_rows = await self.search_chunks(query_vector, fulltext_query, k)
        return fulltext_rows

    async def hybrid_candidates(
        self, query_vector: list[float], fulltext_query: str | None, k: int
    ) -> list[dict[str, Any]]:
        """Simulated `hybrid_candidates`: same rows as `search_chunks`, tagged with `source`, and
        without venue/authors/year/url (those come from `paper_metadata` after ranking)."""
        vector_rows, fulltext_rows = await self.search_chunks(query_vector, fulltext_query, k)
        rows: list[dict[str, Any]] = []
        for source, source_rows in (("vector", vector_rows), ("fulltext", fulltext_rows)):
            for row in source_rows:
                rows.append(
                    {
                        "source": source,
                        "chunk_id": row["chunk_id"],
                        "paper_id": row["paper_id"],
                        "text": row["text"],
                        "title": row["title"],
                        "similarity": row["similarity"],
                        "retrieval_score": row["retrieval_score"],
                    }
                )
        return rows

    async def paper_metadata(self, paper_ids: list[str]) -> list[dict[str, Any]]:
        """Simulated `hybrid_paper_metadata`: one row per known paper, ordered by id."""
        rows: list[dict[str, Any]] = []
        for paper_id in sorted(paper_ids):
            paper = self.papers.get(paper_id)
            if paper is None:
                continue
            authors = [self.authors[a]["name"] for a in self.paper_authors.get(paper_id, [])]
            rows.append(
                {
                    "paper_id": paper_id,
                    "year": paper["year"],
                    "url": paper["url"],
                    "venue": self.venues.get(self.paper_venues.get(paper_id, ""), None),
                    "authors": authors[:3],
                    "author_count": len(authors),
                }
            )
        return rows

    async def seed_papers(self, query_vector: list[float], k: int) -> list[dict[str, Any]]:
        """Simulated nearest papers: same one-chunk-per-paper vectors as `search_chunks`."""
        vector_rows, _ = await self.search_chunks(query_vector, None, k)
        return [
            {"paper_id": row["paper_id"], "title": row["title"], "similarity": row["similarity"]}
            for row in vector_rows
        ]

    async def paper_concepts(self, paper_ids: list[str]) -> list[dict[str, Any]]:
        """Concept nodes of the given papers, with how many papers each node has in total."""
        concept_sources: list[tuple[str, dict[str, str], dict[str, list[str]]]] = [
            ("Task", self.tasks, self.paper_tasks),
            ("Method", self.methods, self.paper_methods),
            ("Dataset", self.datasets, self.paper_datasets),
            ("Topic", self.topics, {paper: [topic] for paper, topic in self.paper_topics.items()}),
        ]
        rows: list[dict[str, Any]] = []
        for label, names, paper_links in concept_sources:
            for node_id, name in names.items():
                node_papers = [paper for paper, nodes in paper_links.items() if node_id in nodes]
                seed_paper_ids = [paper for paper in paper_ids if paper in node_papers]
                if not seed_paper_ids:
                    continue
                rows.append(
                    {
                        "node_id": node_id,
                        "label": label,
                        "name": name,
                        "seed_paper_ids": seed_paper_ids,
                        "node_papers": len(node_papers),
                    }
                )
        return rows

    async def paper_concept_edges(
        self, paper_ids: list[str], per_paper_limit: int = PAPER_CONCEPT_EDGES_PER_PAPER
    ) -> list[dict[str, Any]]:
        """Simulated `hybrid_paper_concepts`: one row per paper -> concept edge, at most
        `per_paper_limit` edges per paper (lowest node ids first, like the template)."""
        concept_sources: list[tuple[str, dict[str, str], dict[str, list[str]]]] = [
            ("ADDRESSES_TASK", self.tasks, self.paper_tasks),
            ("USES_METHOD", self.methods, self.paper_methods),
            ("EVALUATED_ON", self.datasets, self.paper_datasets),
            ("HAS_TOPIC", self.topics, {paper: [topic] for paper, topic in self.paper_topics.items()}),
        ]
        rows: list[dict[str, Any]] = []
        for predicate, names, paper_links in concept_sources:
            for paper_id in paper_ids:
                for node_id in paper_links.get(paper_id, []):
                    band, evidence = self.edge_quality.get((paper_id, node_id), (None, None))
                    rows.append(
                        {
                            "paper_id": paper_id,
                            "node_id": node_id,
                            "predicate": predicate,
                            "name": names[node_id],
                            "confidence_band": band,
                            "evidence_texts": evidence,
                            "node_papers": sum(1 for nodes in paper_links.values() if node_id in nodes),
                        }
                    )
        rows.sort(key=lambda row: (row["paper_id"], row["node_id"]))
        capped_rows: list[dict[str, Any]] = []
        edges_per_paper: dict[str, int] = {}
        for row in rows:
            kept = edges_per_paper.get(row["paper_id"], 0)
            if kept >= per_paper_limit:
                continue
            edges_per_paper[row["paper_id"]] = kept + 1
            capped_rows.append(row)
        return capped_rows
