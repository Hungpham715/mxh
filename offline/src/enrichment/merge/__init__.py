"""Merge rule-based and LLM extractions into enrichment entities + edges with provenance.

Merge policy (deterministic, documented):
- LLM surfaces are canonicalized through the gazetteer when possible (resolved_by=gazetteer);
  unknown surfaces get a slug id (resolved_by=slug) and are kept but ranked lower in reports.
- Edges are unique per (type, from_id, to_id) and aggregate evidence across papers, mirroring
  the v1 convention in src/graph/derive.py.
- source_kind = "agreement" when BOTH extractors produced the same edge (highest trust without
  human review), otherwise the name of the single extractor that produced it.
- LLM relations whose endpoint type contradicts the relation schema (e.g. evaluated_on pointing
  at a method) are dropped and counted in stats.drop_reasons.
"""
from __future__ import annotations

from collections import Counter
import re
from typing import Any

from src.enrichment.gazetteer import Gazetteer, slugify
from src.enrichment.schema import (ENRICH_REL_TYPES, ENRICH_VERSION, ENTITY_TYPE_TO_LABEL,
                                   MAX_EVIDENCE_PER_EDGE, best_band, is_generic_surface)

from src.enrichment.merge.surfaces import (
    _ACRONYM_KIND,
    _ENTITY_TYPE_TO_PAPER_REL,
    _EXPECTED_SOURCE_TYPE,
    _EXPECTED_TARGET_TYPE,
    _PAREN_ACRONYM,
    _TRAILING_ACRONYM,
    _TYPE_SUFFIX,
    _canonical_llm_surface,
    _canonicalize_llm,
    _clean_llm_surface,
    _explicit_acronym,
    _unreliable_llm_surface,
    canonicalize,
)
from src.enrichment.merge.accumulators import (
    _EdgeAcc,
    _EntityAcc,
)
from src.enrichment.merge.merging import (
    merge_all,
)

__all__ = [
    'Any',
    'Counter',
    'ENRICH_REL_TYPES',
    'ENRICH_VERSION',
    'ENTITY_TYPE_TO_LABEL',
    'Gazetteer',
    'MAX_EVIDENCE_PER_EDGE',
    'annotations',
    'best_band',
    'canonicalize',
    'is_generic_surface',
    'merge_all',
    're',
    'slugify',
]
