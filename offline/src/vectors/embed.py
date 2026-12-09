"""Embed abstract chunks with a local Ollama embedding model, with a resumable on-disk cache."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

from src.common import DATA, PROCESSED, log, read_jsonl, write_json, write_jsonl
from src.vectors.chunking import CHUNKER_VERSION, VECTOR_SCOPE_ID, build_chunks

VECTORS_DIR = DATA / "vectors"
DEFAULT_EMBED_MODEL = "bge-m3"


def embed_texts(client: httpx.Client, ollama_url: str, model: str, texts: list[str]) -> list[list[float]]:
    """One Ollama /api/embed call; raises on any transport or shape problem (no silent zeros)."""
    response = client.post(f"{ollama_url.rstrip('/')}/api/embed", json={"model": model, "input": texts})
    response.raise_for_status()
    vectors = response.json().get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise RuntimeError(f"Ollama returned {type(vectors).__name__} for {len(texts)} inputs")
    return vectors


def _load_cache(path: Path, model: str) -> dict[str, dict[str, Any]]:
    """Cached vectors keyed by chunk id; an entry is reused only for the same model and text."""
    if not path.exists():
        return {}
    cache: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("model") == model:
                cache[row["id"]] = row
    return cache


def run_embed(processed: Path = PROCESSED, out_dir: Path = VECTORS_DIR, model: str = DEFAULT_EMBED_MODEL,
              ollama_url: str = "http://127.0.0.1:11434", batch_size: int = 16,
              limit: int | None = None) -> int:
    papers = read_jsonl(processed / "papers.jsonl")
    chunks = build_chunks(papers)
    if limit is not None:
        chunks = chunks[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "chunks.jsonl", [{k: v for k, v in c.items() if k != "embed_input"} for c in chunks])

    cache_path = out_dir / "embeddings.jsonl"
    cache = _load_cache(cache_path, model)
    todo = [c for c in chunks if cache.get(c["id"], {}).get("text_sha") != c["text_sha"]]
    log.info("chunks=%d cached=%d to_embed=%d model=%s", len(chunks), len(chunks) - len(todo), len(todo), model)

    started = time.time()
    with httpx.Client(timeout=300) as client, open(cache_path, "a", encoding="utf-8") as handle:
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            vectors = embed_texts(client, ollama_url, model, [c["embed_input"] for c in batch])
            for chunk, vector in zip(batch, vectors, strict=True):
                row = {"id": chunk["id"], "model": model, "text_sha": chunk["text_sha"],
                       "dims": len(vector), "vector": [round(float(x), 6) for x in vector]}
                cache[chunk["id"]] = row
                handle.write(json.dumps(row) + "\n")
            handle.flush()
            done = min(start + batch_size, len(todo))
            if done % (batch_size * 10) == 0 or done == len(todo):
                log.info("embedded %d/%d (%.0fs)", done, len(todo), time.time() - started)

    dims = {cache[c["id"]]["dims"] for c in chunks if c["id"] in cache}
    if len(dims) != 1:
        log.error("inconsistent embedding dimensions: %s", sorted(dims))
        return 1
    manifest = {
        "scope_id": VECTOR_SCOPE_ID, "chunker_version": CHUNKER_VERSION, "model": model,
        "dimensions": dims.pop(), "papers": len({c["paper_id"] for c in chunks}), "chunks": len(chunks),
        "embedded_now": len(todo), "seconds": round(time.time() - started, 1),
        "finished_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(out_dir / "manifest.json", manifest)
    log.info("vector manifest: %s", manifest)
    return 0
