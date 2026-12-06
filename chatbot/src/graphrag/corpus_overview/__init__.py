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
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from graphrag.corpus_overview.detection import (
    COMMUNITY_MARKERS,
    GENERIC_MENTION_WORDS,
    SCOPE_MARKERS,
    STRONG_GLOBAL_PHRASES,
    THEME_MARKERS,
    TREND_MARKERS,
    GlobalFocus,
    _contains_any,
    _contains_word_phrase,
    detect_global_question,
)
from graphrag.corpus_overview.facts import (
    _source,
    _sources_for,
    overview_facts,
)
from graphrag.corpus_overview.limits import (
    LARGE_COMMUNITIES,
    MIN_COMMUNITY_LABEL_PAPERS,
    MIN_TREND_PAPERS,
    TOP_COMMUNITIES,
    TOP_THEMES,
    TOP_TRENDS,
)
from graphrag.corpus_overview.model import (
    AuthorCommunity,
    CommunityReport,
    CorpusOverview,
    CorpusPaper,
    ThemeStat,
    TrendStat,
    load_author_communities,
    papers_from_rows,
)
from graphrag.corpus_overview.reports import (
    _build_community_report,
    _communities_section,
    _community_sort_key,
    _names_with_counts,
    _themes_section,
    _top_counts,
    _trend_line,
    _trend_stats,
    _year_span,
    assign_paper_community,
)
from graphrag.evidence import EvidenceNormalizer
from graphrag.intent_parser import grounding_form
from graphrag.models import EntityMention, GraphFact


def build_overview(
    papers: list[CorpusPaper], author_communities: dict[str, AuthorCommunity]
) -> CorpusOverview:
    """Summarise the whole corpus: communities ("map") then corpus-wide themes ("reduce")."""
    # 1. Group papers by community.
    papers_by_community: dict[str, list[CorpusPaper]] = {}
    for paper in papers:
        community_id = assign_paper_community(paper, author_communities)
        if community_id is None:
            continue
        papers_by_community.setdefault(community_id, []).append(paper)

    ranked_communities = sorted(
        papers_by_community.items(),
        key=lambda item: (-len(item[1]), _community_sort_key(item[0])),
    )
    large_communities = ranked_communities[:LARGE_COMMUNITIES]

    # 2. Map: one report per reported community.
    reports = [
        _build_community_report(community_id, community_papers, author_communities)
        for community_id, community_papers in ranked_communities[:TOP_COMMUNITIES]
    ]

    # 3. Reduce: corpus-wide theme counts plus breadth across large communities.
    task_counter: Counter[str] = Counter()
    topic_counter: Counter[str] = Counter()
    method_counter: Counter[str] = Counter()
    sample_ids: dict[str, list[str]] = {}
    for paper in sorted(papers, key=lambda item: ((item.year or 0) * -1, item.paper_id)):
        task_counter.update(paper.tasks)
        topic_counter.update(paper.topics)
        method_counter.update(paper.methods)
        for task in paper.tasks:
            samples = sample_ids.setdefault(task, [])
            if len(samples) < 2:
                samples.append(paper.paper_id)

    tasks_by_large_community = [
        {task for paper in community_papers for task in paper.tasks}
        for _, community_papers in large_communities
    ]
    themes: list[ThemeStat] = []
    for name, count in _top_counts(task_counter, TOP_THEMES):
        breadth = sum(1 for community_tasks in tasks_by_large_community if name in community_tasks)
        themes.append(
            ThemeStat(
                name=name,
                paper_count=count,
                community_count=breadth,
                sample_paper_ids=sample_ids.get(name, []),
            )
        )

    # 4. Trends over years for themes large enough to compare.
    years = sorted({paper.year for paper in papers if paper.year is not None})
    papers_by_year = {year: 0 for year in years}
    for paper in papers:
        if paper.year is not None:
            papers_by_year[paper.year] += 1
    rising: list[TrendStat] = []
    falling: list[TrendStat] = []
    if len(years) >= 2:
        trend_candidates = [name for name, count in task_counter.items() if count >= MIN_TREND_PAPERS]
        trends = _trend_stats(papers, sorted(trend_candidates), years)
        trends.sort(key=lambda stat: (-stat.share_change, stat.name))
        rising = [stat for stat in trends if stat.share_change > 0][:TOP_TRENDS]
        falling_sorted = sorted(trends, key=lambda stat: (stat.share_change, stat.name))
        falling = [stat for stat in falling_sorted if stat.share_change < 0][:TOP_TRENDS]

    return CorpusOverview(
        paper_count=len(papers),
        years=years,
        task_labelled_papers=sum(1 for paper in papers if paper.tasks),
        themes=themes,
        topics=_top_counts(topic_counter, 6),
        top_methods=_top_counts(method_counter, 5),
        communities=reports,
        community_total=len(papers_by_community),
        papers_in_communities=sum(len(items) for items in papers_by_community.values()),
        large_community_count=len(large_communities),
        papers_by_year=papers_by_year,
        rising=rising,
        falling=falling,
        papers_by_id={paper.paper_id: paper for paper in papers},
    )

def _trends_section(overview: CorpusOverview) -> list[str]:
    if len(overview.years) < 2:
        return ["Xu hướng theo năm: corpus chỉ có một năm nên không so sánh được."]
    first_year = overview.years[0]
    last_year = overview.years[-1]
    per_year = ", ".join(f"{year}: {count} bài" for year, count in overview.papers_by_year.items())
    lines = [
        f"Xu hướng theo năm ({per_year}). So sánh tỉ lệ bài có chủ đề giữa {first_year} và {last_year}, "
        f"chỉ xét chủ đề có từ {MIN_TREND_PAPERS} bài:"
    ]
    if overview.rising:
        lines.append("Tăng mạnh nhất:")
        lines.extend(_trend_line(stat) for stat in overview.rising)
    if overview.falling:
        lines.append("Giảm mạnh nhất:")
        lines.extend(_trend_line(stat) for stat in overview.falling)
    if not overview.rising and not overview.falling:
        lines.append("- Không có chủ đề đủ lớn thay đổi rõ rệt.")
    return lines


def compose_overview_answer(overview: CorpusOverview, focus: GlobalFocus) -> tuple[str, list[str]]:
    """Deterministic Vietnamese answer; the section the user asked about comes first."""
    if overview.paper_count == 0:
        return "Không đọc được bài báo nào trong corpus nên không thể tổng hợp toàn cục.", []

    header = f"Tổng quan toàn corpus: {overview.paper_count} bài"
    if overview.years:
        header += f" ({_year_span(overview.years[0], overview.years[-1])})"
    header += (
        f", {overview.task_labelled_papers} bài có nhãn Task. Câu hỏi toàn cục được trả lời bằng cách "
        "tổng hợp mọi bài và mọi cộng đồng, không chỉ vài bài gần nhất."
    )

    sections = {
        "themes": _themes_section(overview),
        "communities": _communities_section(overview),
        "trends": _trends_section(overview),
    }
    order: list[GlobalFocus] = [focus]
    for name in ("themes", "communities", "trends"):
        if name != focus:
            order.append(name)  # type: ignore[arg-type]

    blocks = [header]
    for name in order:
        blocks.append("\n".join(sections[name]))
    blocks.append(
        "Lưu ý: nhãn Task/Method được trích tự động từ abstract; bài không có nhãn không được đếm, "
        "và thiếu nhãn không có nghĩa bài không thuộc chủ đề đó. Kết quả chỉ trong corpus mẫu, "
        "không phải toàn bộ ngành NLP."
    )
    values = [theme.name for theme in overview.themes]
    return "\n\n".join(blocks), values

__all__ = [
    '_build_community_report',
    '_communities_section',
    '_community_sort_key',
    '_contains_any',
    '_contains_word_phrase',
    '_names_with_counts',
    '_source',
    '_sources_for',
    '_themes_section',
    '_top_counts',
    '_trend_line',
    '_trend_stats',
    '_year_span',
    'Any',
    'AuthorCommunity',
    'COMMUNITY_MARKERS',
    'CommunityReport',
    'CorpusOverview',
    'CorpusPaper',
    'Counter',
    'EntityMention',
    'EvidenceNormalizer',
    'GENERIC_MENTION_WORDS',
    'GlobalFocus',
    'GraphFact',
    'LARGE_COMMUNITIES',
    'Literal',
    'MIN_COMMUNITY_LABEL_PAPERS',
    'MIN_TREND_PAPERS',
    'Path',
    'SCOPE_MARKERS',
    'STRONG_GLOBAL_PHRASES',
    'THEME_MARKERS',
    'TOP_COMMUNITIES',
    'TOP_THEMES',
    'TOP_TRENDS',
    'TREND_MARKERS',
    'ThemeStat',
    'TrendStat',
    'annotations',
    'assign_paper_community',
    'build_overview',
    'compose_overview_answer',
    'csv',
    'dataclass',
    'detect_global_question',
    'field',
    'grounding_form',
    'load_author_communities',
    'overview_facts',
    'papers_from_rows',
]
