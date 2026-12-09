"""Idempotent Neo4j loader for abstract chunks, their embeddings, and the search indexes.

Safety contract (mirrors src/graph/load.py and src/enrichment/load_enrichment.py):
- Only MERGE; never DELETE/DROP. Base Paper nodes (scope nlpgraph-v1) are only MATCHed.
- Every Chunk node and HAS_CHUNK relationship carries scope_id = nlpgraph-vec-v1.
- Refuses to write when a chunk id already exists under a foreign scope.
- Index creation uses IF NOT EXISTS; counts are verified after import.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from src.common import (
    OUTPUT,
    PROCESSED,
    SCOPE_ID,
    log,
    read_json,
    read_jsonl,
    write_json,
)
from src.graph.load import _batches, _retry, _run, connect, database
from src.vectors.chunking import VECTOR_SCOPE_ID
from src.vectors.embed import VECTORS_DIR, _load_cache

VECTOR_INDEX = "nlpgraph_chunk_embedding"
FULLTEXT_INDEX = "nlpgraph_chunk_text"
CHUNK_CONSTRAINT = "nlpgraph_chunk_id_unique"

# Static Cypher, values only through parameters. setNodeVectorProperty stores a compact
# float32 vector, which is what the vector index reads.
_CHUNK_CYPHER = (
    "UNWIND $rows AS row "
    "MATCH (p:Paper {id: row.paper_id}) WHERE p.scope_id = $paper_scope "
    "MERGE (c:Chunk {id: row.id}) "
    "SET c.text = row.text, c.title = row.title, c.year = row.year, c.ordinal = row.ordinal, "
    "    c.paper_id = row.paper_id, c.text_sha = row.text_sha, c.embedding_model = $model, "
    "    c.chunker_version = row.chunker_version, c.scope_id = $scope "
    "WITH p, c, row "
    "CALL db.create.setNodeVectorProperty(c, 'embedding', row.vector) "
    "MERGE (p)-[r:HAS_CHUNK]->(c) SET r.ordinal = row.ordinal, r.scope_id = $scope "
    "RETURN count(c) AS n"
)


def load_rows(vectors_dir: Path, processed: Path) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    manifest = read_json(vectors_dir / "manifest.json")
    chunks = read_jsonl(vectors_dir / "chunks.jsonl")
    cache = _load_cache(vectors_dir / "embeddings.jsonl", manifest["model"])
    paper_ids = {p["id"] for p in read_jsonl(processed / "papers.jsonl")}
    rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for chunk in chunks:
        cached = cache.get(chunk["id"])
        if chunk["paper_id"] not in paper_ids:
            rejected.append({"id": chunk["id"], "reason": "paper not in processed snapshot"})
            continue
        if cached is None or cached["text_sha"] != chunk["text_sha"]:
            rejected.append({"id": chunk["id"], "reason": "missing or stale embedding"})
            continue
        rows.append({**{k: chunk[k] for k in ("id", "paper_id", "ordinal", "text", "title", "year",
                                              "text_sha", "chunker_version")},
                     "vector": cached["vector"]})
    return rows, manifest, rejected


def ensure_vector_schema(session, dimensions: int) -> None:
    _run(session, f"CREATE CONSTRAINT {CHUNK_CONSTRAINT} IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE")
    # Dimension is an int from our own manifest, never user input.
    _run(session,
         f"CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS FOR (c:Chunk) ON (c.embedding) "
         f"OPTIONS {{indexConfig: {{`vector.dimensions`: {int(dimensions)}, "
         f"`vector.similarity_function`: 'cosine'}}}}")
    _run(session, f"CREATE FULLTEXT INDEX {FULLTEXT_INDEX} IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text, c.title]")


def wait_for_indexes(session, timeout_seconds: int = 300) -> dict[str, Any]:
    deadline = time.time() + timeout_seconds
    states: dict[str, Any] = {}
    while time.time() < deadline:
        rows = _run(session, "SHOW INDEXES YIELD name, state, populationPercent "
                             "WHERE name IN $names RETURN name, state, populationPercent",
                    names=[VECTOR_INDEX, FULLTEXT_INDEX])
        states = {r["name"]: {"state": r["state"], "population": r["populationPercent"]} for r in rows}
        if len(states) == 2 and all(s["state"] == "ONLINE" for s in states.values()):
            return states
        time.sleep(3)
    return states


def _scope_counts(session) -> dict[str, int]:
    nodes = _run(session, "MATCH (c:Chunk) WHERE c.scope_id = $s RETURN count(c) AS c", s=VECTOR_SCOPE_ID)[0]["c"]
    rels = _run(session, "MATCH (:Paper)-[r:HAS_CHUNK]->(:Chunk) WHERE r.scope_id = $s RETURN count(r) AS c",
                s=VECTOR_SCOPE_ID)[0]["c"]
    with_vector = _run(session, "MATCH (c:Chunk) WHERE c.scope_id = $s AND c.embedding IS NOT NULL "
                                "RETURN count(c) AS c", s=VECTOR_SCOPE_ID)[0]["c"]
    return {"chunks": nodes, "has_chunk": rels, "chunks_with_embedding": with_vector}


def run_import_vectors(vectors_dir: Path = VECTORS_DIR, processed: Path = PROCESSED, dry_run: bool = False,
                       batch_size: int = 100) -> int:
    rows, manifest, rejected = load_rows(vectors_dir, processed)
    plan = {
        "scope_id": VECTOR_SCOPE_ID, "paper_scope_referenced": SCOPE_ID, "model": manifest["model"],
        "dimensions": manifest["dimensions"], "chunks": len(rows),
        "papers": len({r["paper_id"] for r in rows}), "rejected": len(rejected),
        "indexes": [VECTOR_INDEX, FULLTEXT_INDEX], "batch_size": batch_size,
    }
    out_dir = OUTPUT / "neo4j"
    write_json(out_dir / ("import_vectors_plan_dry_run.json" if dry_run else "import_vectors_plan.json"), plan)
    print(plan)
    if dry_run:
        log.info("dry run: nothing written to Neo4j")
        return 0
    if rejected:
        log.error("BLOCKED: %d chunks have no valid embedding; run `embed` first", len(rejected))
        return 1

    driver = connect()
    try:
        with driver.session(database=database()) as s:
            before = _scope_counts(s)
            conflicts = []
            ids = [r["id"] for r in rows]
            for i in range(0, len(ids), 2000):
                conflicts += _run(s, "UNWIND $ids AS id MATCH (c:Chunk {id: id}) "
                                     "WHERE coalesce(c.scope_id, '') <> $s RETURN c.id AS id LIMIT 20",
                                  ids=ids[i:i + 2000], s=VECTOR_SCOPE_ID)
            if conflicts:
                write_json(out_dir / "vector_conflicts.json", conflicts)
                log.error("BLOCKED: %d chunk ids already owned by a foreign scope", len(conflicts))
                return 3
            ensure_vector_schema(s, manifest["dimensions"])
            t0 = time.time()
            written = 0
            for batch in _batches(rows, batch_size):
                written += _retry(lambda b=batch: s.execute_write(
                    lambda tx: tx.run(_CHUNK_CYPHER, rows=b, scope=VECTOR_SCOPE_ID, paper_scope=SCOPE_ID,
                                      model=manifest["model"]).single()["n"]), "chunks")
                log.info("chunks merged %d/%d", written, len(rows))
            index_states = wait_for_indexes(s)
            after = _scope_counts(s)
        report = {"plan": plan, "before": before, "after": after, "indexes": index_states,
                  "seconds": round(time.time() - t0, 1),
                  "finished_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        write_json(out_dir / "import_vectors_report_latest.json", report)
        ok = (after["chunks"] == len(rows) and after["has_chunk"] == len(rows)
              and after["chunks_with_embedding"] == len(rows)
              and all(v.get("state") == "ONLINE" for v in index_states.values()) and len(index_states) == 2)
        log.info("vector import %s; %s; indexes=%s", "VERIFIED" if ok else "MISMATCH", after, index_states)
        return 0 if ok else 4
    finally:
        driver.close()
