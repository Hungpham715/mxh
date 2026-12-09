"""Make an isolated, importable snapshot without changing an earlier graph scope."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.common import read_jsonl, write_json, write_jsonl
from src.enrichment.schema import ENRICH_REL_TYPES


def version_snapshot(source: Path, target: Path, scope: str, tag: str) -> None:
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"target is not empty: {target}")
    entities = read_jsonl(source / "entities.jsonl")
    id_map: dict[str, str] = {}
    for entity in entities:
        original = str(entity["id"])
        kind, slug = original.split(":", 1)
        versioned = f"{kind}:{tag}:{slug}"
        id_map[original] = versioned
        entity["canonical_id"] = original
        entity["id"] = versioned
    target.mkdir(parents=True, exist_ok=True)
    write_jsonl(target / "entities.jsonl", entities)
    for rel_type in ENRICH_REL_TYPES:
        edges = read_jsonl(source / f"edges_{rel_type}.jsonl")
        for edge in edges:
            for endpoint in ("from", "to"):
                edge[endpoint] = id_map.get(edge[endpoint], edge[endpoint])
        write_jsonl(target / f"edges_{rel_type}.jsonl", edges)
    stats = json.loads((source / "enrichment_stats.json").read_text(encoding="utf-8"))
    stats["scope_id"] = scope
    stats["versioned_entity_ids"] = True
    stats["source_snapshot"] = str(source)
    before_after = stats.get("before_after")
    if isinstance(before_after, dict) and isinstance(before_after.get("scope_note"), str):
        before_after["scope_note"] = before_after["scope_note"].replace(
            "nlpgraph-enrich-v1", scope
        )
    write_json(target / "enrichment_stats.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    version_snapshot(args.source, args.target, args.scope, args.tag)
