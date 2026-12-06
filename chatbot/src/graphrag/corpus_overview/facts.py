"""Global (corpus-level) questions: community-based summary of the whole corpus.

Why this module exists
----------------------
Questions such as "Các chủ đề nghiên cứu chính trong toàn bộ corpus là gì?" or "What are the
main themes across these papers?" name no entity. Every other route answers from ONE linked
node, and the fallbacks (concept linking, hybrid search) are top-k: they read the few papers
closest to the question. The answer to a global question is spread over the whole corpus, so
top-k retrieval finds nothing useful and the chatbot used to refuse or ask for a name.

What it does (the idea of Microsoft GraphRAG "global search", done deterministically)
-------------------------------------------------------------------------------------
1. `detect_global_question` (pure code, no LLM): decide whether the question is corpus-level
   and which part the user cares about most (themes, communities, or trends).
2. The repository reads every paper once with its Task/Method/Topic labels and author ids
   (one reviewed read-only Cypher template, `corpus_papers`).
3. `build_overview`:
   - assigns each paper to a Louvain co-authorship community (the community most of its
     authors belong to; communities come from the offline SNA snapshot also used by Atlas);
   - "map": builds a short report per large community (size, years, main tasks/methods,
     central authors, representative papers);
   - "reduce": ranks themes over the whole corpus by paper count AND by how many large
     communities work on them, and computes year-over-year trends.
4. `compose_overview_answer` writes the Vietnamese answer from those numbers only.

Pattern classification: community detection + per-community summaries + a reduce step is the
published GraphRAG approach (industry/research pattern). Doing the map/reduce with counting
code instead of LLM calls is a custom choice for this project: the local 0.6B model cannot
summarise hundreds of communities reliably, and every number here stays verifiable.
"""

from __future__ import annotations

from typing import Any

from graphrag.corpus_overview.model import CorpusOverview, CorpusPaper
from graphrag.evidence import EvidenceNormalizer
from graphrag.models import GraphFact

# --- Evidence ----------------------------------------------------------------------------


def _source(paper: CorpusPaper) -> dict[str, str] | None:
    if not paper.url:
        return None
    return {"paper_id": paper.paper_id, "title": paper.title, "url": paper.url}


def _sources_for(overview: CorpusOverview, paper_ids: list[str], limit: int) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    for paper_id in paper_ids:
        paper = overview.papers_by_id.get(paper_id)
        if paper is None:
            continue
        source = _source(paper)
        if source is not None:
            sources.append(source)
        if len(sources) >= limit:
            break
    return sources


def overview_facts(overview: CorpusOverview) -> list[GraphFact]:
    """Facts behind the answer: one per theme and per reported community, with sample papers."""
    rows: list[dict[str, Any]] = []
    for theme in overview.themes:
        rows.append(
            {
                "subject_id": "corpus",
                "predicate": "CORPUS_THEME_TASK",
                "object_id": theme.name,
                "value": {
                    "name": theme.name,
                    "metric": "distinct_paper_count",
                    "metric_value": theme.paper_count,
                    "community_count": theme.community_count,
                    "sources": _sources_for(overview, theme.sample_paper_ids, 2),
                },
                "paper_ids": theme.sample_paper_ids,
            }
        )
    for report in overview.communities:
        representative_ids = report.paper_ids[:2]
        rows.append(
            {
                "subject_id": "corpus",
                "predicate": "CORPUS_COMMUNITY",
                "object_id": f"community:{report.community_id}",
                "value": {
                    "name": f"Community #{report.community_id}",
                    "paper_count": len(report.paper_ids),
                    "author_count": report.author_count,
                    "top_tasks": [name for name, _ in report.top_tasks],
                    "sources": _sources_for(overview, representative_ids, 2),
                },
                "paper_ids": representative_ids,
            }
        )
    return EvidenceNormalizer().normalize(rows)
