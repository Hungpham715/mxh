"""CPU-capable sub-1B LLM extractor via local Ollama.

This is the "small LLM (<= 9B parameters) used for data processing" component of the project:
the same local model that powers the chatbot also performs entity/relation extraction over
the 1,091 abstracts, complementing the deterministic gazetteer baseline in extract_rules.py.

Robustness rules (small models deviate, so every output is validated):
- Ollama is called with a JSON Schema, think=false, temperature=0, and CPU-only inference by
  default (``num_gpu=0``).
- Entity surfaces and relation evidence must be verbatim substrings of the abstract
  (whitespace-normalized, case-insensitive). Anything else is dropped and counted, never kept.
- Relation endpoints must refer to surfaces the model itself extracted in the same response.
- Each result is cached by paper + model + extractor version. Changing a prompt/model can
  therefore never silently reuse an incompatible old response.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from src.common import log
from src.enrichment.schema import is_generic_surface
from src.enrichment.textutil import split_sentences, sentence_at

from src.enrichment.extract_llm.config import DEFAULT_BASE_URL, DEFAULT_MODEL, EXTRACTOR, EXTRACTOR_VERSION
from src.enrichment.extract_llm.transport import _cache_path, call_ollama
from src.enrichment.extract_llm.validation import parse_and_validate



def extract_paper_llm(paper: dict[str, Any], cache_dir: Path, base_url: str = DEFAULT_BASE_URL,
                      model: str = DEFAULT_MODEL, max_attempts: int = 3,
                      num_gpu: int = 0) -> dict[str, Any]:
    """Extract one paper, using the on-disk cache when present (resume-friendly).

    Failures are NOT cached, so a re-run retries them. The returned record carries
    "error" instead of entities/relations when all attempts failed.
    """
    paper_id = paper["id"]
    path = _cache_path(cache_dir, paper_id, model)
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    abstract = (paper.get("abstract") or "").strip()
    if not abstract:
        record: dict[str, Any] = {"paper_id": paper_id, "extractor": EXTRACTOR,
                                  "extractor_version": EXTRACTOR_VERSION, "model": model,
                                  "entities": [], "relations": [], "drops": [],
                                  "skipped": "empty_abstract"}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return record

    last_error = ""
    for attempt in range(1, max_attempts + 1):
        try:
            started = time.perf_counter()
            retry_temperature = 0.0 if attempt == 1 else 0.3
            response = call_ollama(
                base_url,
                model,
                abstract,
                temperature=retry_temperature,
                num_predict=(2048 if attempt == 1 else 3072) if base_url.rstrip("/") == "https://api.empiriolabs.ai/v1"
                            else (768 if attempt == 1 else 1024),
                num_gpu=num_gpu,
            )
            duration_ms = int((time.perf_counter() - started) * 1000)
            content = str(response.get("message", {}).get("content") or "")
            entities, relations, drops, auto_added = parse_and_validate(content, abstract)
            if not entities and not relations and any(d["reason"] == "invalid_json" for d in drops):
                last_error = "invalid_json"
                continue  # retry generation once more before giving up
            record = {"paper_id": paper_id, "extractor": EXTRACTOR,
                      "extractor_version": EXTRACTOR_VERSION, "model": model,
                      "entities": entities, "relations": relations, "drops": drops,
                      "auto_added_endpoints": auto_added,
                      "duration_ms": duration_ms,
                      "eval_count": response.get("eval_count"),
                      "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            return record
        except (httpx.HTTPError, json.JSONDecodeError, OSError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            log.warning("llm extract %s attempt %d failed: %s", paper_id, attempt, last_error[:120])
            time.sleep(2 * attempt)
    return {"paper_id": paper_id, "extractor": EXTRACTOR, "extractor_version": EXTRACTOR_VERSION,
            "model": model, "error": last_error}
