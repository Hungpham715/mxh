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


_EXPECTED_TARGET_TYPE = {"USES_METHOD": "method", "ADDRESSES_TASK": "task",
                         "EVALUATED_ON": "dataset", "METHOD_EVALUATED_ON": "dataset"}
_EXPECTED_SOURCE_TYPE = {"METHOD_EVALUATED_ON": "method"}
# Paper-anchored relation implied by mentioning an entity of each type.
_ENTITY_TYPE_TO_PAPER_REL = {"method": "USES_METHOD", "dataset": "EVALUATED_ON",
                             "task": "ADDRESSES_TASK"}


def _unreliable_llm_surface(surface: str, entity_type: str, resolved_by: str) -> bool:
    """Reject obvious descriptions that cannot be reusable graph entities.

    Curated aliases are exempt. Unknown dataset names must have some name-like signal;
    quantities and all-lowercase descriptions of corpora are not dataset identities.
    Long task spans are usually copied clauses rather than task names.
    """
    if resolved_by != "slug":
        return False
    cleaned = surface.strip()
    words = cleaned.split()
    if entity_type == "dataset":
        if re.search(r"\b\d+\s+out\s+of\s+\d+\b", cleaned, re.IGNORECASE):
            return True
        if not (any(ch.isupper() for ch in cleaned) or any(ch.isdigit() for ch in cleaned)):
            return True
    if entity_type == "task" and (len(cleaned) > 75 or len(words) > 9):
        return True
    if entity_type == "method" and re.fullmatch(
        r"(?:f1[- ]?score|precision|recall|accuracy|top[- ]?\d+ accuracy)", cleaned, re.IGNORECASE
    ):
        return True
    return False


def canonicalize(surface: str, entity_type: str, gazetteer: Gazetteer) -> tuple[str, str]:
    """Resolve an extractor surface to a canonical entity id.

    Returns (entity_id, resolved_by). resolved_by is 'gazetteer' when the curated list knows
    the surface, otherwise 'slug' (id derived mechanically from the surface text).
    """
    gazetteer_id = gazetteer.resolve_surface(surface, entity_type)
    if gazetteer_id is not None:
        return gazetteer_id, "gazetteer"
    return f"{entity_type}:{slugify(surface)}", "slug"


_PAREN_ACRONYM = re.compile(r"\(([A-Z][A-Z0-9-]{1,15})\)")
# A bare trailing acronym is less explicit than a parenthesized one. Require at least four
# characters so ordinary final tokens such as "IRC" in "Ubuntu IRC" are not collapsed.
_TRAILING_ACRONYM = re.compile(r"(?:^|\s)([A-Z][A-Z0-9-]{3,15})$")
_ACRONYM_KIND = re.compile(
    r"^([A-Z][A-Z0-9-]{1,15})\s+"
    r"(?:framework|method|model|algorithm|approach|system|optimization)$",
    re.IGNORECASE,
)
_TYPE_SUFFIX = re.compile(
    r"\s+(?:datasets?|benchmarks?|corpora|corpus|frameworks?|methods?|models?|"
    r"algorithms?|approaches?|systems?)\s*$",
    re.IGNORECASE,
)


def _clean_llm_surface(surface: str) -> str:
    return re.sub(r"\s+", " ", surface).strip(" \t\r\n,;:.")


def _explicit_acronym(surface: str, context: str = "") -> tuple[str, str] | None:
    """Return ``(expanded surface, acronym)`` when the copied text states that mapping."""
    parenthesized = _PAREN_ACRONYM.search(surface)
    if parenthesized:
        expanded = _clean_llm_surface(surface[:parenthesized.start()])
        expanded = _TYPE_SUFFIX.sub("", expanded).strip()
        if expanded:
            return expanded, parenthesized.group(1)

    # The model may copy only the expansion while its evidence still contains the explicit
    # ``expansion (ACRONYM)`` construction. Keep this strictly extractive and adjacency based.
    cleaned_context = _clean_llm_surface(context)
    if surface and cleaned_context:
        pattern = re.compile(
            re.escape(surface) + r"\s*\(([A-Z][A-Z0-9-]{1,15})\)",
            re.IGNORECASE,
        )
        match = pattern.search(cleaned_context)
        if match:
            return _clean_llm_surface(surface), match.group(1)
    return None


def _canonical_llm_surface(surface: str, context: str = "") -> str:
    """Reduce an extractive LLM span to its reusable scientific name.

    Small models often copy a descriptive span instead of the name itself, for example
    ``Ubuntu IRC dataset`` or ``Multi-Turn Safety Alignment (MTSA) framework``.  This
    normalization is deliberately domain-general: it strips only an explicit entity-kind
    suffix and prefers an acronym that is literally present in the copied span.  Evidence
    continues to retain the original verbatim surface.
    """
    cleaned = _clean_llm_surface(surface)
    acronym_pair = _explicit_acronym(cleaned, context)
    if acronym_pair:
        return acronym_pair[1]
    acronym_kind = _ACRONYM_KIND.fullmatch(cleaned)
    if acronym_kind:
        return acronym_kind.group(1)
    cleaned = _TYPE_SUFFIX.sub("", cleaned).strip()
    trailing = _TRAILING_ACRONYM.search(cleaned)
    if trailing and len(cleaned.split()) > 1:
        return trailing.group(1)
    return cleaned


def _canonicalize_llm(
    surface: str,
    claimed_type: str,
    gazetteer: Gazetteer,
    context: str = "",
) -> tuple[str, str, str, str]:
    """Canonicalize an LLM surface and repair a type contradicted by an exact gazetteer hit.

    Returns ``(entity_id, entity_type, resolved_by, display_surface)``.  The claimed type is
    preferred.  Cross-type repair is allowed only when the entire normalized surface matches
    one curated alias, preventing a long descriptive phrase from being relabelled merely
    because it happens to contain a known name.
    """
    cleaned = _clean_llm_surface(surface)
    acronym_pair = _explicit_acronym(cleaned, context)
    # Prefer a curated full expansion over its acronym. This keeps established terms such as
    # "supervised fine-tuning (SFT)" stable while still using the explicit acronym for a newly
    # introduced name that the gazetteer cannot know.
    candidates = [cleaned]
    if acronym_pair:
        candidates.extend(acronym_pair)
    normalized = _canonical_llm_surface(cleaned, context)
    candidates.append(normalized)
    candidates = list(dict.fromkeys(candidate for candidate in candidates if candidate))

    for candidate in candidates:
        entity_id = gazetteer.resolve_surface(candidate, claimed_type)
        if entity_id is not None:
            return entity_id, claimed_type, "gazetteer", candidate

    exact_other = []
    for candidate in candidates:
        for entity_type in ENTITY_TYPE_TO_LABEL:
            if entity_type == claimed_type:
                continue
            entity_id = gazetteer.resolve_surface(candidate, entity_type)
            if entity_id is not None:
                exact_other.append((entity_id, entity_type, candidate))
    if len(exact_other) == 1:
        entity_id, entity_type, candidate = exact_other[0]
        return entity_id, entity_type, "gazetteer", candidate
    return f"{claimed_type}:{slugify(normalized)}", claimed_type, "slug", normalized
