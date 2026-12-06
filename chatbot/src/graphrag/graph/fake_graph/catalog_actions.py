"""Catalog action handlers for the fake graph: one method per QueryAction."""

from __future__ import annotations

from typing import Any


class CatalogActionsMixin:
    """Handlers dispatched by `FakeGraphRepository.execute` for each QueryAction."""

    def _author_papers(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        for paper_id in self._papers_for_author(params["author_id"]):
            paper = self.papers[paper_id]
            if params.get("year_from") and paper["year"] < params["year_from"]:
                continue
            if params.get("year_to") and paper["year"] > params["year_to"]:
                continue
            position = self.paper_authors[paper_id].index(params["author_id"]) + 1
            value = {
                "name": paper["title"],
                "title": paper["title"],
                "position": position,
                "sources": [self._source(paper_id)],
            }
            rows.append(
                self._record(
                    params["author_id"],
                    "AUTHORED",
                    paper_id,
                    value,
                    [paper_id],
                    year=paper["year"],
                    title=paper["title"],
                )
            )
        return sorted(rows, key=lambda row: row["year"], reverse=True)

    def _coauthors(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        author_id = params["author_id"]
        evidence: dict[str, list[str]] = {}
        for paper_id in self._papers_for_author(author_id):
            for other_id in self.paper_authors[paper_id]:
                if other_id != author_id:
                    evidence.setdefault(other_id, []).append(paper_id)
        rows = []
        for other_id, paper_ids in evidence.items():
            sources = [self._source(paper_id) for paper_id in paper_ids]
            value = {
                "name": self.authors[other_id]["name"],
                "shared_count": len(paper_ids),
                "sources": sources,
            }
            rows.append(self._record(author_id, "COAUTHORED_WITH", other_id, value, paper_ids))
        return sorted(rows, key=lambda row: (-row["value"]["shared_count"], row["value"]["name"]))

    def _shared_papers(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        for paper_id, authors in self.paper_authors.items():
            if params["author_id"] not in authors or params["other_author_id"] not in authors:
                continue
            paper = self.papers[paper_id]
            value = {"name": paper["title"], "title": paper["title"], "sources": [self._source(paper_id)]}
            rows.append(
                self._record(
                    params["author_id"],
                    "SHARED_PAPER_WITH",
                    params["other_author_id"],
                    value,
                    [paper_id],
                    year=paper["year"],
                    title=paper["title"],
                )
            )
        return rows

    def _author_affiliations(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        for (author_id, paper_id), institution_id in self.affiliations.items():
            if author_id != params["author_id"]:
                continue
            paper = self.papers[paper_id]
            value = {
                "name": self.institutions[institution_id],
                "paper_title": paper["title"],
                "sources": [self._source(paper_id)],
            }
            rows.append(
                self._record(
                    author_id,
                    "AFFILIATED_WITH_ON_PAPER",
                    institution_id,
                    value,
                    [paper_id],
                    year=paper["year"],
                    title=paper["title"],
                )
            )
        return rows

    def _coauthor_affiliations(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        author_id = params["author_id"]
        for paper_id in self._papers_for_author(author_id):
            for coauthor_id in self.paper_authors[paper_id]:
                if coauthor_id == author_id:
                    continue
                institution_id = self.affiliations.get((coauthor_id, paper_id))
                if institution_id is None:
                    continue
                paper = self.papers[paper_id]
                value = {
                    "name": self.institutions[institution_id],
                    "coauthor_id": coauthor_id,
                    "coauthor_name": self.authors[coauthor_id]["name"],
                    "paper_title": paper["title"],
                    "sources": [self._source(paper_id)],
                }
                rows.append(
                    self._record(
                        author_id,
                        "COAUTHOR_AFFILIATION_ON_SHARED_PAPER",
                        institution_id,
                        value,
                        [paper_id],
                        year=paper["year"],
                        title=paper["title"],
                    )
                )
        return rows

    def _paper_authors(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        paper_id = params["paper_id"]
        paper = self.papers[paper_id]
        rows = []
        for index, author_id in enumerate(self.paper_authors[paper_id], start=1):
            predicate = "FIRST_AUTHOR_OF" if index == 1 else "OTHER_AUTHOR_OF"
            value = {
                "name": self.authors[author_id]["name"],
                "position": index,
                "sources": [self._source(paper_id)],
            }
            rows.append(
                self._record(
                    paper_id,
                    predicate,
                    author_id,
                    value,
                    [paper_id],
                    year=paper["year"],
                    title=paper["title"],
                )
            )
        return rows

    def _paper_summary(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        paper_id = params["paper_id"]
        paper = self.papers[paper_id]
        abstract = paper.get("abstract")
        if not abstract:
            return []
        return [self._record(
            paper_id, "PAPER_ABSTRACT", None,
            {"abstract": abstract, "sources": [self._source(paper_id)]},
            [paper_id], year=paper["year"], title=paper["title"],
        )]

    def _topic_papers(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        for paper_id, topic_id in self.paper_topics.items():
            if topic_id != params["topic_id"]:
                continue
            paper = self.papers[paper_id]
            if params.get("year_from") and paper["year"] < params["year_from"]:
                continue
            if params.get("year_to") and paper["year"] > params["year_to"]:
                continue
            value = {
                "name": paper["title"],
                "title": paper["title"],
                "rule_id": "synthetic",
                "sources": [self._source(paper_id)],
            }
            rows.append(
                self._record(
                    topic_id,
                    "HAS_LABELLED_PAPER",
                    paper_id,
                    value,
                    [paper_id],
                    year=paper["year"],
                    title=paper["title"],
                )
            )
        return rows

    def _paper_venue(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        paper_id = params["paper_id"]
        venue_id = self.paper_venues[paper_id]
        paper = self.papers[paper_id]
        value = {"name": self.venues[venue_id], "kind": "conference", "sources": [self._source(paper_id)]}
        return [
            self._record(
                paper_id, "APPEARS_IN", venue_id, value, [paper_id], year=paper["year"], title=paper["title"]
            )
        ]

    def _paper_citations(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        direction = params.get("direction", "both")
        for citing_id, cited_id in self.citations:
            if params["paper_id"] == citing_id and direction in {"outgoing", "both"}:
                other_id, predicate = cited_id, "CITES_IN_CORPUS"
            elif params["paper_id"] == cited_id and direction in {"incoming", "both"}:
                other_id, predicate = citing_id, "CITED_BY_IN_CORPUS"
            else:
                continue
            paper = self.papers[other_id]
            value = {"name": paper["title"], "title": paper["title"], "sources": [self._source(other_id)]}
            rows.append(
                self._record(
                    params["paper_id"],
                    predicate,
                    other_id,
                    value,
                    [other_id],
                    year=paper["year"],
                    title=paper["title"],
                )
            )
        return rows

    def _org_collaborations(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        institution_id = params["institution_id"]
        evidence: dict[str, list[str]] = {}
        for paper_id, authors in self.paper_authors.items():
            institutions = {
                self.affiliations[(author_id, paper_id)]
                for author_id in authors
                if (author_id, paper_id) in self.affiliations
            }
            if institution_id not in institutions:
                continue
            for other_id in institutions:
                if other_id != institution_id:
                    evidence.setdefault(other_id, []).append(paper_id)
        rows = []
        for other_id, paper_ids in evidence.items():
            value = {
                "name": self.institutions[other_id],
                "shared_count": len(paper_ids),
                "sources": [self._source(paper_id) for paper_id in paper_ids],
            }
            rows.append(self._record(institution_id, "ORG_COAUTHORED_WITH", other_id, value, paper_ids))
        return rows

    def _author_path(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        start = params["author_id"]
        target = params["other_author_id"]
        queue: list[tuple[str, list[str], list[str]]] = [(start, [start], [])]
        visited = {start}
        while queue:
            current, author_path, paper_path = queue.pop(0)
            if current == target:
                value = {
                    "name": self.authors[target]["name"],
                    "author_ids": author_path,
                    "author_names": [self.authors[author_id]["name"] for author_id in author_path],
                    "hop_count": len(author_path) - 1,
                    "sources": [self._source(paper_id) for paper_id in paper_path],
                }
                return [self._record(start, "COAUTHOR_PATH", target, value, paper_path)]
            if len(author_path) > 6:
                continue
            for row in self._coauthors({"author_id": current}):
                neighbor = row["object_id"]
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                queue.append((neighbor, [*author_path, neighbor], [*paper_path, row["paper_ids"][0]]))
        return []

    def _network_top(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        _ = params
        rows = []
        for author_id, data in self.authors.items():
            coauthors = self._coauthors({"author_id": author_id})
            value = {
                "name": data["name"],
                "metric": "distinct_coauthor_count",
                "metric_value": len(coauthors),
                "shared_paper_edge_sum": sum(row["value"]["shared_count"] for row in coauthors),
                "sources": [],
            }
            rows.append(self._record("network", "RANKED_BY_COAUTHOR_COUNT", author_id, value, []))
        return sorted(rows, key=lambda row: (-row["value"]["metric_value"], row["value"]["name"]))
