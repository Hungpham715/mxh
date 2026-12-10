"""Multi-hop execution for the fake graph (same row shape as the Neo4j hop templates)."""

from __future__ import annotations

from graphrag.graph.base import GraphQueryResult


class HopActionsMixin:
    """`execute_hop` and its edge-expansion helper over the fake fixtures."""

    async def execute_hop(
        self, hop_name: str, from_ids: list[str], paper_ids: list[str] | None, limit: int
    ) -> GraphQueryResult:
        """Simulated multi-hop step with the same row shape as the Neo4j hop templates."""
        wanted = set(from_ids)
        evidence: dict[tuple[str, str], list[str]] = {}
        for from_id, to_id, paper_id in self._hop_edges(hop_name):
            if from_id not in wanted:
                continue
            if paper_ids is not None and paper_id not in paper_ids:
                continue
            evidence.setdefault((from_id, to_id), []).append(paper_id)

        records = []
        # Same order as the Neo4j templates: target id, then source id.
        ordered_edges = sorted(evidence.items(), key=lambda item: (item[0][1], item[0][0]))
        for (from_id, to_id), edge_paper_ids in ordered_edges:
            value = {
                "name": self._node_name(to_id),
                "sources": [self._source(paper_id) for paper_id in edge_paper_ids],
            }
            record = self._record(from_id, f"HOP_{hop_name.upper()}", to_id, value, edge_paper_ids)
            record["source_url"] = None
            records.append(record)
        return GraphQueryResult(records=records[:limit], truncated=len(records) > limit)

    def _hop_edges(self, hop_name: str) -> list[tuple[str, str, str]]:
        """(from_id, to_id, evidence paper_id) triples for one hop direction."""
        forward: list[tuple[str, str, str]] = []
        if hop_name in {"author_to_paper", "paper_to_author"}:
            for paper_id, author_ids in self.paper_authors.items():
                for author_id in author_ids:
                    forward.append((author_id, paper_id, paper_id))
            if hop_name == "paper_to_author":
                return [(to_id, from_id, paper_id) for from_id, to_id, paper_id in forward]
            return forward

        if hop_name == "paper_to_first_author":
            return [
                (paper_id, author_ids[0], paper_id)
                for paper_id, author_ids in self.paper_authors.items()
                if author_ids
            ]

        if hop_name == "author_to_coauthor":
            for paper_id, author_ids in self.paper_authors.items():
                for author_id in author_ids:
                    for other_id in author_ids:
                        if other_id != author_id:
                            forward.append((author_id, other_id, paper_id))
            return forward

        if hop_name in {"author_to_institution", "institution_to_author"}:
            for (author_id, paper_id), institution_id in self.affiliations.items():
                forward.append((author_id, institution_id, paper_id))
            if hop_name == "institution_to_author":
                return [(to_id, from_id, paper_id) for from_id, to_id, paper_id in forward]
            return forward

        # Paper <-> Method/Dataset/Task/Topic/Venue.
        links_by_label: dict[str, dict[str, list[str]]] = {
            "method": self.paper_methods,
            "dataset": self.paper_datasets,
            "task": self.paper_tasks,
            "topic": {paper_id: [topic_id] for paper_id, topic_id in self.paper_topics.items()},
            "venue": {paper_id: [venue_id] for paper_id, venue_id in self.paper_venues.items()},
        }
        for label, links in links_by_label.items():
            if hop_name not in {f"paper_to_{label}", f"{label}_to_paper"}:
                continue
            for paper_id, node_ids in links.items():
                for node_id in node_ids:
                    forward.append((paper_id, node_id, paper_id))
            if hop_name == f"{label}_to_paper":
                return [(to_id, from_id, paper_id) for from_id, to_id, paper_id in forward]
            return forward
        raise ValueError(f"unknown hop {hop_name}")
