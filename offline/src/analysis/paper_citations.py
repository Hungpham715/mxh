"""Directed in-corpus paper citation analysis and PageRank outputs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import networkx as nx

from src.common import write_json

PAGERANK_ALPHA = 0.85


def analyze(
    papers: list[dict[str, Any]],
    citation_edges: list[dict[str, Any]],
    *,
    alpha: float = PAGERANK_ALPHA,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Calculate PageRank on the directed Paper-CITES-Paper corpus projection.

    An edge points from the citing paper to the cited paper, so PageRank flows
    toward cited papers. Only papers and citations in the validated snapshot are
    accepted; silently adding an unknown paper would break provenance.
    """
    graph = nx.DiGraph()
    by_id = {paper["id"]: paper for paper in papers}
    for paper_id in sorted(by_id):
        paper = by_id[paper_id]
        graph.add_node(
            paper_id,
            title=paper["title"],
            year=paper["year"],
            source_url=paper["source_url"],
        )

    for edge in sorted(citation_edges, key=lambda row: (row["from"], row["to"])):
        citing, cited = edge["from"], edge["to"]
        unknown = [paper_id for paper_id in (citing, cited) if paper_id not in by_id]
        if unknown:
            raise ValueError(
                f"CITES edge references unknown paper(s): {', '.join(unknown)}"
            )
        if citing == cited:
            raise ValueError(f"self-citation edge is not allowed: {citing}")
        graph.add_edge(citing, cited)

    scores = (
        nx.pagerank(graph, alpha=alpha, weight=None)
        if graph.number_of_nodes() and graph.number_of_edges()
        else {}
    )
    ranked_ids = sorted(scores, key=lambda paper_id: (-scores[paper_id], paper_id))
    metric_rows = [
        {
            "paper_id": paper_id,
            "title": graph.nodes[paper_id]["title"],
            "year": graph.nodes[paper_id]["year"],
            "in_degree": graph.in_degree(paper_id),
            "out_degree": graph.out_degree(paper_id),
            "pagerank": round(float(scores.get(paper_id, 0.0)), 10),
            "source_url": graph.nodes[paper_id]["source_url"],
        }
        for paper_id in sorted(graph.nodes())
    ]
    top10 = [
        {
            "paper_id": paper_id,
            "title": graph.nodes[paper_id]["title"],
            "year": graph.nodes[paper_id]["year"],
            "score": round(float(scores[paper_id]), 10),
            "internal_citations_received": graph.in_degree(paper_id),
            "internal_references_outgoing": graph.out_degree(paper_id),
            "citing_paper_ids": sorted(graph.predecessors(paper_id))[:5],
            "source_url": graph.nodes[paper_id]["source_url"],
        }
        for paper_id in ranked_ids[:10]
    ]
    result = {
        "schema_version": "paper-citation-pagerank-v1",
        "projection": "Paper-CITES-Paper only (directed, citing -> cited, in-corpus edges only)",
        "source": "local_derived_edges",
        "status": "computed"
        if graph.number_of_edges()
        else "undetermined_no_citation_edges",
        "algorithm": {
            "name": "networkx.pagerank",
            "alpha": alpha,
            "weight": None,
            "edge_direction": "citing -> cited",
        },
        "stats": {
            "papers_total": graph.number_of_nodes(),
            "citation_edges": graph.number_of_edges(),
            "papers_with_incoming_citations": sum(
                1 for node in graph if graph.in_degree(node) > 0
            ),
            "papers_with_outgoing_citations": sum(
                1 for node in graph if graph.out_degree(node) > 0
            ),
            "isolates": nx.number_of_isolates(graph),
            "weakly_connected_components": nx.number_weakly_connected_components(graph)
            if graph.number_of_nodes()
            else 0,
        },
        "top10_pagerank": top10,
        "edges": [
            {
                "source": citing,
                "target": cited,
            }
            for citing, cited in sorted(graph.edges())
        ],
        "caveats": [
            "CITES contains only citations whose source and target papers are both in this sampled corpus",
            "citation PageRank is structural prominence in this snapshot, not paper quality or total scholarly impact",
            (
                "papers without an in-corpus citation edge cannot be compared as if complete "
                "citation coverage were available"
            ),
        ],
    }
    return result, metric_rows


def build_author_paper_index(
    papers: list[dict[str, Any]],
    authorship_edges: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the complete paper list for every author in the validated snapshot."""
    papers_by_id = {paper["id"]: paper for paper in papers}
    by_author: dict[str, list[dict[str, Any]]] = {}
    seen: set[tuple[str, str]] = set()
    for edge in sorted(authorship_edges, key=lambda row: (row["from"], row["to"])):
        author_id, paper_id = edge["from"], edge["to"]
        if paper_id not in papers_by_id:
            raise ValueError(f"authorship edge references unknown paper: {paper_id}")
        pair = (author_id, paper_id)
        if pair in seen:
            continue
        seen.add(pair)
        paper = papers_by_id[paper_id]
        by_author.setdefault(author_id, []).append(
            {
                "paper_id": paper_id,
                "title": paper["title"],
                "year": paper["year"],
                "source_url": paper["source_url"],
            }
        )
    for entries in by_author.values():
        entries.sort(key=lambda row: (-int(row["year"]), row["title"], row["paper_id"]))
    return {
        "schema_version": "author-papers-v1",
        "source": "local_derived_edges",
        "authors": dict(sorted(by_author.items())),
    }


def write_outputs(
    out: Path,
    result: dict[str, Any],
    metric_rows: list[dict[str, Any]],
    author_papers: dict[str, Any] | None = None,
) -> None:
    """Write the citation-network summary and one metric row per paper."""
    write_json(out / "paper_citation_network.json", result)
    with open(out / "paper_metrics.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "paper_id",
                "title",
                "year",
                "in_degree",
                "out_degree",
                "pagerank",
                "source_url",
            ),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(metric_rows)
    if author_papers is not None:
        write_json(out / "author_papers.json", author_papers)
