"""Global (corpus-level) questions: community-based summary of the whole corpus.

Why this module exists
----------------------
Questions such as "Các chủ đề nghiên cứu chính trong toàn bộ corpus là gì?" name no entity.
Every other route answers from ONE linked node, and the fallbacks are top-k. The answer to a
global question is spread over the whole corpus, so the graph reads every paper once and
summarises deterministically (Microsoft GraphRAG "global search", done with counting code).

A year or a sub-field in the question ("xu hướng năm 2024", "các bài về RAG") restricts every
count to that subset of papers before the map/reduce runs.

Package layout:
- ``detection``: markers, patterns and the GlobalQuestion value object
- ``scope_detection``: detect_global_question / detect_global_scope (pure code, no LLM)
- ``model``: CorpusPaper / CorpusOverview dataclasses, papers_from_rows, Louvain loader
- ``limits``: map/reduce constants
- ``reports``: community map helpers, answer sections, compose_overview_answer
- ``facts``: overview_facts evidence rows
"""

from __future__ import annotations

from collections import Counter

from graphrag.corpus_overview.detection import (
    COMMUNITY_MARKERS,
    GENERIC_MENTION_WORDS,
    SCOPE_MARKERS,
    STRONG_GLOBAL_PHRASES,
    THEME_MARKERS,
    TREND_MARKERS,
    GlobalFocus,
    GlobalQuestion,
    _contains_any,
    _contains_word_phrase,
)
from graphrag.corpus_overview.facts import _source, _sources_for, overview_facts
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
    compose_overview_answer,
)
from graphrag.corpus_overview.scope_detection import (
    detect_global_question,
    detect_global_scope,
)
from graphrag.intent_parser import grounding_form


def _label_matches_domain(label: str, domain_form: str) -> bool:
    """A label belongs to a sub-field when it contains it as whole words, or spells its acronym.

    "Abstractive Summarization" is in "Summarization"; "Retrieval-Augmented Generation" is "RAG".
    """
    label_form = grounding_form(label)
    if f" {domain_form} " in f" {label_form} ":
        return True
    is_acronym = " " not in domain_form and 2 <= len(domain_form) <= 6
    if is_acronym:
        initials = "".join(word[0] for word in label_form.split())
        return initials == domain_form
    return False


def scope_papers(papers: list[CorpusPaper], year: int | None, domain: str | None) -> list[CorpusPaper]:
    """Papers of one year and/or one sub-field (any of its Task/Method/Topic labels matches)."""
    domain_form = grounding_form(domain) if domain else None
    kept: list[CorpusPaper] = []
    for paper in papers:
        if year is not None and paper.year != year:
            continue
        if domain_form is not None:
            labels = [*paper.tasks, *paper.methods, *paper.topics]
            if not any(_label_matches_domain(label, domain_form) for label in labels):
                continue
        kept.append(paper)
    return kept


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


__all__ = [
    'AuthorCommunity',
    'COMMUNITY_MARKERS',
    'CommunityReport',
    'CorpusOverview',
    'CorpusPaper',
    'GENERIC_MENTION_WORDS',
    'GlobalFocus',
    'GlobalQuestion',
    'LARGE_COMMUNITIES',
    'MIN_COMMUNITY_LABEL_PAPERS',
    'MIN_TREND_PAPERS',
    'SCOPE_MARKERS',
    'STRONG_GLOBAL_PHRASES',
    'THEME_MARKERS',
    'TOP_COMMUNITIES',
    'TOP_THEMES',
    'TOP_TRENDS',
    'TREND_MARKERS',
    'ThemeStat',
    'TrendStat',
    '_build_community_report',
    '_communities_section',
    '_community_sort_key',
    '_contains_any',
    '_contains_word_phrase',
    '_label_matches_domain',
    '_names_with_counts',
    '_source',
    '_sources_for',
    '_themes_section',
    '_top_counts',
    '_trend_line',
    '_trend_stats',
    '_year_span',
    'assign_paper_community',
    'build_overview',
    'compose_overview_answer',
    'detect_global_question',
    'detect_global_scope',
    'load_author_communities',
    'overview_facts',
    'papers_from_rows',
    'scope_papers',
]
