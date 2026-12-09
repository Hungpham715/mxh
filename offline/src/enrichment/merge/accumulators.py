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



class _EntityAcc:
    """Mutable accumulator for one canonical entity across both extractors."""

    def __init__(self, entity_id: str, entity_type: str, name: str, resolved_by: str):
        self.entity_id = entity_id
        self.entity_type = entity_type
        self.name = name
        self.resolved_by = resolved_by
        self.extractors: set[str] = set()
        self.mention_count = 0
        self.papers: set[str] = set()
        self.surfaces: Counter[str] = Counter()
        self.evidence: list[dict[str, Any]] = []

    def add(self, extractor: str, paper_id: str, surface: str, evidence: dict[str, Any] | None,
            mentions: int = 1) -> None:
        self.extractors.add(extractor)
        self.papers.add(paper_id)
        self.surfaces[surface] += mentions
        self.mention_count += mentions
        if evidence is not None and len(self.evidence) < MAX_EVIDENCE_PER_EDGE:
            self.evidence.append({"paper_id": paper_id, "surface": surface, **evidence})

    def record(self) -> dict[str, Any]:
        return {
            "id": self.entity_id, "entity_type": self.entity_type,
            "label": ENTITY_TYPE_TO_LABEL[self.entity_type],
            "name": self.name, "resolved_by": self.resolved_by,
            "extractors": sorted(self.extractors), "mention_count": self.mention_count,
            "n_papers": len(self.papers),
            # Keep the complete membership set separate from the bounded display evidence.
            # Semantic evaluation and downstream provenance must not infer paper coverage from
            # the three-example evidence preview.
            "evidence_paper_ids": sorted(self.papers),
            "aliases": [s for s, _ in self.surfaces.most_common(8)],
            "evidence": sorted(self.evidence, key=lambda e: (e["paper_id"], str(e.get("sentence_index"))))[:MAX_EVIDENCE_PER_EDGE],
        }


class _EdgeAcc:
    """Mutable accumulator for one (type, from, to) edge across papers and extractors."""

    def __init__(self, rel_type: str, from_id: str, to_id: str):
        self.rel_type = rel_type
        self.from_id = from_id
        self.to_id = to_id
        self.extractors: set[str] = set()
        self.bands: list[str] = []
        self.papers: set[str] = set()
        self.years: list[int] = []
        self.evidence: list[dict[str, Any]] = []

    def add(self, extractor: str, band: str, paper_id: str, year: int | None,
            evidence_items: list[dict[str, Any]]) -> None:
        self.extractors.add(extractor)
        self.bands.append(band)
        self.papers.add(paper_id)
        if year is not None:
            self.years.append(year)
        for item in evidence_items:
            self.evidence.append({"paper_id": paper_id, **item})

    def record(self) -> dict[str, Any]:
        papers = sorted(self.papers)
        years = sorted(set(self.years))
        agreement = self.extractors == {"rules", "llm"}
        evidence = sorted(self.evidence, key=lambda e: (e["paper_id"], str(e.get("sentence_index"))))
        return {
            "type": self.rel_type, "from": self.from_id, "to": self.to_id,
            "source_kind": "agreement" if agreement else sorted(self.extractors)[0],
            "extractors": sorted(self.extractors),
            "confidence_band": "agreement" if agreement else best_band(self.bands),
            "verification_status": "unverified",
            "evidence_paper_ids": papers, "evidence_count": len(papers),
            "evidence": evidence[:MAX_EVIDENCE_PER_EDGE],
            "first_year": years[0] if years else None, "last_year": years[-1] if years else None,
            "years": years, "build_version": ENRICH_VERSION,
        }
