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

from src.enrichment.extract_llm.config import DEFAULT_MODEL, EXTRACTION_SCHEMA, EXTRACTOR_VERSION, SYSTEM_PROMPT



def _normalize(text: str) -> str:
    """Whitespace-normalized lowercase form, used only for substring verification."""
    return re.sub(r"\s+", " ", text).strip().lower()


def _clean_key(value: str) -> str:
    return re.sub(r"[\s-]+", "_", str(value).strip().lower())


def _cache_path(cache_dir: Path, paper_id: str, model: str = DEFAULT_MODEL) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", paper_id)
    model_key = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    version_key = re.sub(r"[^A-Za-z0-9._-]", "_", EXTRACTOR_VERSION)
    return cache_dir / model_key / version_key / f"{safe}.json"


def call_ollama(base_url: str, model: str, abstract: str, timeout_seconds: float = 180.0,
                temperature: float = 0.0, num_predict: int = 768,
                num_gpu: int = 0) -> dict[str, Any]:
    """One synchronous chat completion. Returns the parsed Ollama response dict.

    temperature > 0 is used on retries: greedy decoding is deterministic, so retrying a
    degenerate/truncated generation at temperature 0 would reproduce the exact same failure.
    """
    if base_url.rstrip('/') == "https://api.empiriolabs.ai/v1":
        key = os.environ.get("EMPIRIOLABS_API_KEY")
        if not key:
            raise ValueError("EMPIRIOLABS_API_KEY is required for EmpirioLabs inference")
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Abstract:\n{abstract}\n\nExtract JSON."},
            ],
            "temperature": temperature,
            "max_tokens": num_predict,
            "enable_thinking": False,
            "response_format": {"type": "json_object"},
        }
        response = httpx.post(
            f"{base_url.rstrip('/')}/chat/completions", json=payload,
            headers={"Authorization": f"Bearer {key}"}, timeout=timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        return {"message": {"content": body["choices"][0]["message"]["content"]},
                "eval_count": body.get("usage", {}).get("completion_tokens")}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Abstract:\n{abstract}\n\nExtract JSON."},
        ],
        "stream": False,
        "think": False,
        "format": EXTRACTION_SCHEMA,
        # The old 320-token ceiling was enough for precision-first output but can truncate the
        # longer candidate lists needed for recall. 768 stays bounded for a sub-1B CPU model.
        # The longest abstract in this frozen 1,091-paper snapshot is 1,917 characters;
        # 2,048 tokens comfortably covers prompt + abstract + bounded response. Keeping this
        # explicit also allows six parallel CPU slots within less context memory than 4x4,096.
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "num_ctx": 4096,
            "num_gpu": num_gpu,
        },
    }
    response = httpx.post(f"{base_url.rstrip('/')}/api/chat", json=payload, timeout=timeout_seconds)
    response.raise_for_status()
    return response.json()
