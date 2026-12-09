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

from src.enrichment.extract_llm.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    EXTRACTION_SCHEMA,
    EXTRACTOR,
    EXTRACTOR_VERSION,
    SYSTEM_PROMPT,
    _INFERRED_TARGET_TYPE,
    _REL_MAP,
    _TYPE_MAP,
)
from src.enrichment.extract_llm.transport import (
    _cache_path,
    _clean_key,
    _normalize,
    call_ollama,
)
from src.enrichment.extract_llm.validation import (
    parse_and_validate,
)
from src.enrichment.extract_llm.extract import (
    extract_paper_llm,
)

__all__ = [
    'Any',
    'DEFAULT_BASE_URL',
    'DEFAULT_MODEL',
    'EXTRACTION_SCHEMA',
    'EXTRACTOR',
    'EXTRACTOR_VERSION',
    'Path',
    'SYSTEM_PROMPT',
    'annotations',
    'call_ollama',
    'extract_paper_llm',
    'httpx',
    'is_generic_surface',
    'json',
    'log',
    'os',
    'parse_and_validate',
    're',
    'sentence_at',
    'split_sentences',
    'time',
]
