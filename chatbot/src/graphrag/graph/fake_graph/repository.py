"""FakeGraphRepository core: constructor, action dispatch, and shared record helpers."""

from __future__ import annotations

from typing import Any

from graphrag.graph.base import EntityRecord, GraphQueryResult
from graphrag.graph.fake_graph.asset_actions import AssetActionsMixin
from graphrag.graph.fake_graph.catalog_actions import CatalogActionsMixin
from graphrag.graph.fake_graph.fixtures import (
    AFFILIATIONS,
    AUTHORS,
    CITATIONS,
    DATASETS,
    EDGE_QUALITY,
    INSTITUTIONS,
    METHODS,
    PAPER_AUTHORS,
    PAPER_DATASETS,
    PAPER_METHODS,
    PAPER_TASKS,
    PAPER_TOPICS,
    PAPER_VENUES,
    PAPERS,
    TASKS,
    TOPICS,
    VENUES,
)
from graphrag.graph.fake_graph.hop_actions import HopActionsMixin
from graphrag.graph.fake_graph.search_actions import SearchActionsMixin
from graphrag.models import QueryAction, QueryStep


class FakeGraphRepository(
    CatalogActionsMixin, SearchActionsMixin, AssetActionsMixin, HopActionsMixin
):
    name = "fake"

    def __init__(self) -> None:
        self.authors = AUTHORS
        self.papers = PAPERS
        self.institutions = INSTITUTIONS
        self.venues = VENUES
        self.topics = TOPICS
        self.methods = METHODS
        self.datasets = DATASETS
        self.tasks = TASKS
        self.paper_authors = PAPER_AUTHORS
        self.affiliations = AFFILIATIONS
        self.paper_topics = PAPER_TOPICS
        self.paper_venues = PAPER_VENUES
        self.citations = CITATIONS
        self.paper_methods = PAPER_METHODS
        self.paper_datasets = PAPER_DATASETS
        self.paper_tasks = PAPER_TASKS
        self.edge_quality = EDGE_QUALITY

    async def entity_catalog(self, *, force_refresh: bool = False) -> list[EntityRecord]:
        _ = force_refresh
        records: list[EntityRecord] = []
        for entity_id, data in self.authors.items():
            records.append(EntityRecord(entity_id, "Author", data["name"], data["identity_status"]))
        for entity_id, data in self.papers.items():
            records.append(EntityRecord(entity_id, "Paper", data["title"]))
        for entity_id, name in self.institutions.items():
            records.append(EntityRecord(entity_id, "Institution", name))
        for entity_id, name in self.venues.items():
            records.append(EntityRecord(entity_id, "Venue", name))
        for entity_id, name in self.topics.items():
            records.append(EntityRecord(entity_id, "Topic", name))
        for entity_id, name in self.methods.items():
            records.append(EntityRecord(entity_id, "Method", name))
        for entity_id, name in self.datasets.items():
            records.append(EntityRecord(entity_id, "Dataset", name))
        for entity_id, name in self.tasks.items():
            records.append(EntityRecord(entity_id, "Task", name))
        return records

    async def execute(self, step: QueryStep) -> GraphQueryResult:
        handlers = {
            QueryAction.AUTHOR_PAPERS: self._author_papers,
            QueryAction.COAUTHORS: self._coauthors,
            QueryAction.SHARED_PAPERS: self._shared_papers,
            QueryAction.AUTHOR_AFFILIATIONS: self._author_affiliations,
            QueryAction.COAUTHOR_AFFILIATIONS: self._coauthor_affiliations,
            QueryAction.PAPER_AUTHORS: self._paper_authors,
            QueryAction.PAPER_SUMMARY: self._paper_summary,
            QueryAction.TOPIC_PAPERS: self._topic_papers,
            QueryAction.PAPER_VENUE: self._paper_venue,
            QueryAction.PAPER_CITATIONS: self._paper_citations,
            QueryAction.ORG_COLLABORATIONS: self._org_collaborations,
            QueryAction.AUTHOR_PATH: self._author_path,
            QueryAction.NETWORK_TOP: self._network_top,
            QueryAction.PAPER_METHODS: self._paper_methods,
            QueryAction.METHOD_PAPERS: self._method_papers,
            QueryAction.PAPER_DATASETS: self._paper_datasets,
            QueryAction.DATASET_PAPERS: self._dataset_papers,
            QueryAction.PAPER_TASKS: self._paper_tasks,
            QueryAction.TASK_PAPERS: self._task_papers,
            QueryAction.METHOD_TRENDS: self._method_trends,
        }
        records = handlers[step.action](step.params)
        limit = min(step.limit, 100)
        return GraphQueryResult(records=records[:limit], truncated=len(records) > limit)

    async def corpus_papers(self, limit: int) -> GraphQueryResult:
        """Simulated `corpus_papers`: every paper with labels and author ids, ordered by id."""
        records = []
        for paper_id in sorted(self.papers):
            paper = self.papers[paper_id]
            topic_id = self.paper_topics.get(paper_id)
            records.append(
                {
                    "paper_id": paper_id,
                    "title": paper["title"],
                    "year": paper["year"],
                    "url": paper["url"],
                    "author_ids": list(self.paper_authors.get(paper_id, [])),
                    "topics": [self.topics[topic_id]] if topic_id else [],
                    "tasks": [self.tasks[item] for item in self.paper_tasks.get(paper_id, [])],
                    "methods": [self.methods[item] for item in self.paper_methods.get(paper_id, [])],
                }
            )
        return GraphQueryResult(records=records[:limit], truncated=len(records) > limit)

    async def health(self) -> tuple[bool, str]:
        return True, "synthetic graph ready"

    async def preview(self) -> dict[str, Any]:
        return {
            "watermark": "SIMULATED — no real LLM/DB",
            "nodes": {
                "Author": len(self.authors),
                "Paper": len(self.papers),
                "Institution": len(self.institutions),
                "Venue": len(self.venues),
                "Topic": len(self.topics),
                "Method": len(self.methods),
                "Dataset": len(self.datasets),
                "Task": len(self.tasks),
            },
            "relationship_types": [action.value for action in QueryAction],
        }

    async def close(self) -> None:
        return None

    def _node_name(self, node_id: str) -> str:
        if node_id in self.authors:
            return self.authors[node_id]["name"]
        if node_id in self.papers:
            return self.papers[node_id]["title"]
        for names in (self.institutions, self.venues, self.topics, self.methods, self.datasets, self.tasks):
            if node_id in names:
                return names[node_id]
        return node_id

    def _source(self, paper_id: str) -> dict[str, str]:
        paper = self.papers[paper_id]
        return {"paper_id": paper_id, "title": paper["title"], "url": paper["url"]}

    def _record(
        self,
        subject_id: str,
        predicate: str,
        object_id: str | None,
        value: Any,
        paper_ids: list[str],
        *,
        year: int | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        source_url = self.papers[paper_ids[0]]["url"] if len(paper_ids) == 1 else None
        return {
            "subject_id": subject_id,
            "predicate": predicate,
            "object_id": object_id,
            "value": value,
            "paper_ids": paper_ids,
            "source_url": source_url,
            "year": year,
            "title": title,
        }

    def _papers_for_author(self, author_id: str) -> list[str]:
        return [paper_id for paper_id, authors in self.paper_authors.items() if author_id in authors]
