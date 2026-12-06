"""Read-only adapter from offline analysis artifacts to the Atlas UI contract."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


class AtlasSnapshotError(RuntimeError):
    """Raised when the real offline snapshot is missing or malformed."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise AtlasSnapshotError(f"cannot read {path.name}: {type(error).__name__}") from error
    if not isinstance(value, dict):
        raise AtlasSnapshotError(f"{path.name} must contain a JSON object")
    return value


def load_atlas_snapshot(
    data_dir: Path,
    *,
    max_nodes: int = 6000,
    max_edges: int = 18000,
    max_paper_nodes: int = 1200,
) -> dict[str, Any]:
    """Build the interactive network from real, versioned offline outputs.

    Defaults cover the full v1 author projection (5,430 authors / 16,754 edges) and every
    paper node; the caps remain as an explicit payload bound for the browser.
    """
    required = {
        "counts": data_dir / "graph_counts.json",
        "network": data_dir / "author_network.json",
        "metrics": data_dir / "author_metrics.csv",
        "edges": data_dir / "author_projection_edges.csv",
        "small_world": data_dir / "knowledge_graph_small_world.json",
        "author_papers": data_dir / "author_papers.json",
    }
    missing = [path.name for path in required.values() if not path.is_file()]
    if missing:
        raise AtlasSnapshotError(f"missing real analysis artifacts: {', '.join(sorted(missing))}")

    counts = _read_json(required["counts"])
    network = _read_json(required["network"])
    small_world = _read_json(required["small_world"])
    author_papers = _read_json(required["author_papers"])
    sensitivity_path = data_dir / "small_world_subnetworks.json"
    sensitivity = _read_json(sensitivity_path) if sensitivity_path.is_file() else None
    # The paper-citation explorer is a local-only view: its artifacts are optional, and
    # the snapshot simply omits paper_graph when they are not present.
    paper_network_path = data_dir / "paper_citation_network.json"
    paper_metrics_path = data_dir / "paper_metrics.csv"

    with open(required["metrics"], encoding="utf-8", newline="") as handle:
        metric_rows = list(csv.DictReader(handle))
    metrics_by_id = {row["author_id"]: row for row in metric_rows}
    papers_by_author = author_papers.get("authors")
    if not isinstance(papers_by_author, dict):
        raise AtlasSnapshotError("author_papers.json must contain an authors object")
    ranked = sorted(metric_rows, key=lambda row: (-float(row["pagerank"]), row["author_id"]))

    with open(required["edges"], encoding="utf-8", newline="") as handle:
        edge_rows = list(csv.DictReader(handle))
    if len(ranked) <= max_nodes:
        # Full-graph view: every analysed author is visible.
        selected = {row["author_id"] for row in ranked}
    else:
        # Bounded preview: top authors plus the neighbours of the highest-ranked anchors, so
        # the capped view still has inspectable local structure.
        selected = {row["author_id"] for row in ranked[:60]}
        anchors = {row["author_id"] for row in ranked[:20]}
        incident = sorted(
            (row for row in edge_rows if row["min_author_id"] in anchors or row["max_author_id"] in anchors),
            key=lambda row: (-int(row["shared_count"]), row["min_author_id"], row["max_author_id"]),
        )
        for row in incident:
            if len(selected) >= max_nodes:
                break
            selected.update((row["min_author_id"], row["max_author_id"]))
        selected = set(
            sorted(selected, key=lambda node_id: (-float(metrics_by_id[node_id]["pagerank"]), node_id))[
                :max_nodes
            ]
        )

    edges = [
        row for row in edge_rows if row["min_author_id"] in selected and row["max_author_id"] in selected
    ]
    edges.sort(key=lambda row: (-int(row["shared_count"]), row["min_author_id"], row["max_author_id"]))
    edges = edges[:max_edges]
    connected_ids = {node for row in edges for node in (row["min_author_id"], row["max_author_id"])}
    if len(ranked) <= max_nodes:
        # Full-graph view: keep every author, including isolated ones with no coauthor edges.
        visible_ids = selected
    else:
        # Preserve top PageRank isolates in the bounded view as useful ranked results.
        visible_ids = connected_ids | {row["author_id"] for row in ranked[:20]}

    nodes = []
    for node_id in sorted(visible_ids, key=lambda value: (-float(metrics_by_id[value]["pagerank"]), value)):
        row = metrics_by_id[node_id]
        nodes.append(
            {
                "id": node_id,
                "name": row["name"],
                "identity_status": row["identity_status"],
                "degree": int(row["degree"]),
                "weighted_degree": int(row["weighted_degree"]),
                "pagerank": float(row["pagerank"]),
                "community": int(row["community"]) if row["community"] else None,
                "core_number": int(row["core_number"]),
                "papers": papers_by_author.get(node_id, []),
            }
        )
    graph_edges = [
        {
            "id": f"{row['min_author_id']}::{row['max_author_id']}",
            "source": row["min_author_id"],
            "target": row["max_author_id"],
            "shared_count": int(row["shared_count"]),
            "evidence_paper_ids": [value for value in row["paper_ids"].split("|") if value],
        }
        for row in edges
    ]

    paper_graph = None
    if paper_network_path.is_file() and paper_metrics_path.is_file():
        paper_network = _read_json(paper_network_path)
        with open(paper_metrics_path, encoding="utf-8", newline="") as handle:
            paper_metric_rows = list(csv.DictReader(handle))
        paper_metrics_by_id = {row["paper_id"]: row for row in paper_metric_rows}
        raw_paper_edges = paper_network.get("edges")
        if not isinstance(raw_paper_edges, list):
            raise AtlasSnapshotError("paper_citation_network.json must contain an edges array")
        paper_edge_pairs = [
            (str(edge.get("source", "")), str(edge.get("target", "")))
            for edge in raw_paper_edges
            if isinstance(edge, dict)
        ]
        # Every paper belongs to the corpus even when it has no in-corpus CITES edge.
        selected_paper_ids = set(paper_metrics_by_id)
        selected_paper_ids = set(
            sorted(
                selected_paper_ids,
                key=lambda paper_id: (
                    -float(paper_metrics_by_id[paper_id]["pagerank"]),
                    paper_id,
                ),
            )[:max_paper_nodes]
        )
        paper_nodes = [
            {
                "id": paper_id,
                "title": paper_metrics_by_id[paper_id]["title"],
                "year": int(paper_metrics_by_id[paper_id]["year"]),
                "in_degree": int(paper_metrics_by_id[paper_id]["in_degree"]),
                "out_degree": int(paper_metrics_by_id[paper_id]["out_degree"]),
                "pagerank": float(paper_metrics_by_id[paper_id]["pagerank"]),
                "source_url": paper_metrics_by_id[paper_id]["source_url"],
            }
            for paper_id in sorted(
                selected_paper_ids,
                key=lambda value: (-float(paper_metrics_by_id[value]["pagerank"]), value),
            )
        ]
        paper_edges = [
            {
                "id": f"{source}::{target}",
                "source": source,
                "target": target,
            }
            for source, target in paper_edge_pairs
            if source in selected_paper_ids and target in selected_paper_ids
        ]
        paper_graph = {
            "nodes": paper_nodes,
            "edges": paper_edges,
            "stats": {
                **paper_network.get("stats", {}),
                "papers_by_year": dict(sorted(Counter(row["year"] for row in paper_metric_rows).items())),
            },
            "projection": paper_network.get("projection"),
            "bounded": len(selected_paper_ids) < len(paper_metric_rows),
            "max_nodes": max_paper_nodes,
            "caveats": paper_network.get("caveats", []),
        }

    return {
        "schema_version": "atlas-snapshot-v1",
        "source_kind": "real_offline_snapshot",
        "scope_id": "nlpgraph-v1",
        "provenance": {
            "directory": "offline/output/analysis",
            "artifacts": [path.name for path in required.values()]
            + ([sensitivity_path.name] if sensitivity else [])
            + (
                [paper_network_path.name, paper_metrics_path.name]
                if paper_graph is not None
                else []
            ),
            "projection": network.get("projection"),
            "analysis_source": network.get("source"),
        },
        "counts": counts,
        "network_stats": network.get("stats", {}),
        "top_pagerank": network.get("top10_pagerank", []),
        "communities": network.get("communities", {}),
        "community_summary": network.get("community_summary", []),
        "core": network.get("core", {}),
        "small_world": small_world,
        "small_world_sensitivity": sensitivity,
        "graph": {
            "nodes": nodes,
            "edges": graph_edges,
            "bounded": len(visible_ids) < len(metric_rows) or len(graph_edges) < len(edge_rows),
            "max_nodes": max_nodes,
        },
        "paper_graph": paper_graph,
        "caveats": network.get("caveats", []),
    }
