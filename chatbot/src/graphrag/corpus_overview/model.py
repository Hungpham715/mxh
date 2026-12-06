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

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --- Community membership (offline Louvain snapshot) ---------------------------------------


@dataclass(frozen=True)
class AuthorCommunity:
    community_id: str
    name: str
    pagerank: float


def load_author_communities(metrics_csv: Path) -> dict[str, AuthorCommunity]:
    """Read author -> Louvain community from the offline `author_metrics.csv`.

    Authors without co-authors have an empty community and are skipped. A missing file returns
    an empty map: the overview then reports that communities are unavailable instead of
    guessing them.
    """
    if not metrics_csv.is_file():
        return {}
    communities: dict[str, AuthorCommunity] = {}
    with open(metrics_csv, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            community_id = (row.get("community") or "").strip()
            if not community_id:
                continue
            communities[row["author_id"]] = AuthorCommunity(
                community_id=community_id,
                name=row.get("name") or row["author_id"],
                pagerank=float(row.get("pagerank") or 0.0),
            )
    return communities


# --- Data model --------------------------------------------------------------------------


@dataclass(frozen=True)
class CorpusPaper:
    paper_id: str
    title: str
    year: int | None
    url: str | None
    author_ids: list[str]
    topics: list[str]
    tasks: list[str]
    methods: list[str]


@dataclass(frozen=True)
class ThemeStat:
    name: str
    paper_count: int
    # Number of large communities with at least one paper on this theme ("breadth").
    community_count: int
    sample_paper_ids: list[str]


@dataclass(frozen=True)
class CommunityReport:
    community_id: str
    author_count: int
    paper_ids: list[str]
    year_from: int | None
    year_to: int | None
    top_tasks: list[tuple[str, int]]
    top_methods: list[tuple[str, int]]
    central_authors: list[str]


@dataclass(frozen=True)
class TrendStat:
    name: str
    counts_by_year: dict[int, int]
    share_change: float  # share of the last year minus share of the first year, in points


@dataclass
class CorpusOverview:
    paper_count: int
    years: list[int]
    task_labelled_papers: int
    themes: list[ThemeStat]
    topics: list[tuple[str, int]]
    top_methods: list[tuple[str, int]]
    communities: list[CommunityReport]
    community_total: int
    papers_in_communities: int
    large_community_count: int
    papers_by_year: dict[int, int]
    rising: list[TrendStat] = field(default_factory=list)
    falling: list[TrendStat] = field(default_factory=list)
    papers_by_id: dict[str, CorpusPaper] = field(default_factory=dict)


def papers_from_rows(rows: list[dict[str, Any]]) -> list[CorpusPaper]:
    """Turn `corpus_papers` rows into typed papers; rows without an id are skipped."""
    papers: list[CorpusPaper] = []
    for row in rows:
        paper_id = row.get("paper_id")
        if not paper_id:
            continue
        year = row.get("year")
        papers.append(
            CorpusPaper(
                paper_id=str(paper_id),
                title=str(row.get("title") or paper_id),
                year=int(year) if year is not None else None,
                url=row.get("url"),
                author_ids=[str(item) for item in (row.get("author_ids") or [])],
                topics=sorted({str(item) for item in (row.get("topics") or [])}),
                tasks=sorted({str(item) for item in (row.get("tasks") or [])}),
                methods=sorted({str(item) for item in (row.get("methods") or [])}),
            )
        )
    return papers
