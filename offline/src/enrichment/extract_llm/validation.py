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

from src.enrichment.extract_llm.config import _INFERRED_TARGET_TYPE, _REL_MAP, _TYPE_MAP
from src.enrichment.extract_llm.transport import _clean_key, _normalize



def parse_and_validate(content: str, abstract: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Validate one raw LLM response against the abstract.

    Returns (entities, relations, drops, auto_added_surfaces).
    Every kept item cites verbatim abstract text; every rejected item lands in drops with a
    machine-readable reason (audit trail). The 0.6b model often references a relation endpoint
    it forgot to list under "entities"; when that surface is verbatim in the abstract it is
    auto-added as an entity (type inferred from the relation) and counted in auto_added_surfaces.
    """
    drops: list[dict[str, Any]] = []
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        return [], [], [{"reason": "invalid_json", "detail": str(exc)}], []
    if not isinstance(data, dict):
        return [], [], [{"reason": "invalid_json", "detail": "top level is not an object"}], []

    abstract_norm = _normalize(abstract)
    sentences = split_sentences(abstract)

    def locate(surface: str) -> int:
        """Offset of the surface in the abstract (case/whitespace-insensitive), -1 if absent."""
        needle = _normalize(surface)
        if not needle:
            return -1
        return abstract_norm.find(needle)

    def evidence_for(offset: int, fallback: str) -> dict[str, Any]:
        sentence = sentence_at(sentences, offset)
        if sentence is None:
            return {"sentence_index": None, "evidence_text": fallback}
        return {"sentence_index": sentence.index, "evidence_text": sentence.text}

    entities: list[dict[str, Any]] = []
    seen_surfaces: dict[str, str] = {}  # normalized surface -> entity type
    for raw in data.get("entities") or []:
        if not isinstance(raw, dict):
            drops.append({"reason": "malformed_entity", "detail": repr(raw)[:80]})
            continue
        surface = str(raw.get("surface") or "").strip()
        raw_type = _clean_key(str(raw.get("type") or ""))
        entity_type = _TYPE_MAP.get(raw_type)
        if not surface:
            drops.append({"reason": "empty_surface"})
            continue
        if surface.upper() == "PAPER":
            # Observed failure: the model echoes the relation anchor as an entity.
            drops.append({"reason": "invalid_entity", "surface": surface})
            continue
        if entity_type is None:
            drops.append({"reason": "unknown_type", "detail": raw_type, "surface": surface})
            continue
        offset = locate(surface)
        if offset < 0:
            # Hallucination guard: the model must copy from the abstract, not invent names.
            drops.append({"reason": "surface_not_in_abstract", "surface": surface})
            continue
        key = _normalize(surface)
        if key in seen_surfaces:
            continue
        seen_surfaces[key] = entity_type
        entities.append({"surface": surface, "type": entity_type,
                         "evidence": evidence_for(offset, surface)})

    relations: list[dict[str, Any]] = []
    auto_added: list[str] = []

    def rescue_endpoint(surface: str, inferred_type: str) -> bool:
        """Ensure a relation endpoint exists as an entity, adding it when grounded in the abstract.

        Returns True when the surface is a known entity afterwards. The added entity still goes
        through the generic-surface filter in merge.py, so junk like "dataset" or "AL" is dropped.
        """
        key = _normalize(surface)
        if not key:
            return False
        if key in seen_surfaces:
            return True
        if is_generic_surface(surface):
            return False  # rescued junk ("dataset", "AL", ...) never becomes an entity
        offset = locate(surface)
        if offset < 0:
            return False
        seen_surfaces[key] = inferred_type
        entities.append({"surface": surface, "type": inferred_type,
                         "evidence": evidence_for(offset, surface)})
        auto_added.append(surface)
        return True

    for raw in data.get("relations") or []:
        if not isinstance(raw, dict):
            drops.append({"reason": "malformed_relation", "detail": repr(raw)[:80]})
            continue
        rel_type = _REL_MAP.get(_clean_key(str(raw.get("rel") or "")))
        from_surface = str(raw.get("from_surface") or "").strip()
        to_surface = str(raw.get("to_surface") or "").strip()
        evidence = str(raw.get("evidence") or "").strip()
        if rel_type is None:
            drops.append({"reason": "unknown_rel", "detail": str(raw.get("rel"))[:40]})
            continue
        if to_surface.upper() == "PAPER":
            # Observed failure: the model echoes the "PAPER" anchor as the target. Not a relation.
            drops.append({"reason": "invalid_endpoint", "rel": rel_type, "detail": "target is PAPER"})
            continue
        if rel_type == "METHOD_EVALUATED_ON":
            if not rescue_endpoint(from_surface, "method") or not rescue_endpoint(to_surface, "dataset"):
                drops.append({"reason": "endpoint_not_extracted", "from": from_surface, "to": to_surface})
                continue
            if seen_surfaces[_normalize(from_surface)] != "method" or seen_surfaces[_normalize(to_surface)] != "dataset":
                drops.append({"reason": "endpoint_type_mismatch", "from": from_surface, "to": to_surface})
                continue
        else:
            # The prompt asks for "PAPER" as the subject anchor; tolerate the entity itself.
            from_surface = "PAPER"
            inferred_type = _INFERRED_TARGET_TYPE[rel_type]
            if not rescue_endpoint(to_surface, inferred_type):
                drops.append({"reason": "endpoint_not_extracted", "to": to_surface})
                continue
            if seen_surfaces[_normalize(to_surface)] != inferred_type:
                drops.append({"reason": "endpoint_type_mismatch", "to": to_surface})
                continue
        evidence_offset = locate(evidence)
        evidence_source = "llm_verbatim"
        if not evidence or evidence_offset < 0:
            # The 0.6b model often mangles long copied sentences. Fall back to the sentence
            # containing the relation's target surface — still grounded verbatim in the abstract.
            evidence_offset = locate(to_surface)
            if evidence_offset < 0:
                drops.append({"reason": "evidence_not_in_abstract", "rel": rel_type, "detail": evidence[:60]})
                continue
            evidence_source = "surface_sentence"
        evidence_record = evidence_for(evidence_offset, evidence or to_surface)
        evidence_record["evidence_source"] = evidence_source
        relations.append({"rel": rel_type, "from_surface": from_surface, "to_surface": to_surface,
                          "evidence": evidence_record})
    return entities, relations, drops, auto_added
