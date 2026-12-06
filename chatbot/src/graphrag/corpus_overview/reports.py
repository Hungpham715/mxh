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

from collections import Counter

from graphrag.corpus_overview.limits import MIN_COMMUNITY_LABEL_PAPERS
from graphrag.corpus_overview.model import (
    AuthorCommunity,
    CommunityReport,
    CorpusOverview,
    CorpusPaper,
    TrendStat,
)


def _community_sort_key(community_id: str) -> tuple[int, str]:
    # Louvain ids are numeric strings; sort "2" before "10" but stay safe for other ids.
    if community_id.isdigit():
        return (int(community_id), community_id)
    return (10**9, community_id)


def assign_paper_community(paper: CorpusPaper, author_communities: dict[str, AuthorCommunity]) -> str | None:
    """The community most of the paper's authors belong to (ties: lowest id)."""
    votes: Counter[str] = Counter()
    for author_id in paper.author_ids:
        membership = author_communities.get(author_id)
        if membership is not None:
            votes[membership.community_id] += 1
    if not votes:
        return None
    ranked = sorted(votes.items(), key=lambda item: (-item[1], _community_sort_key(item[0])))
    return ranked[0][0]


def _top_counts(counter: Counter[str], limit: int, min_count: int = 1) -> list[tuple[str, int]]:
    kept = [(name, count) for name, count in counter.items() if count >= min_count]
    ranked = sorted(kept, key=lambda item: (-item[1], item[0]))
    return ranked[:limit]


def _build_community_report(
    community_id: str,
    papers: list[CorpusPaper],
    author_communities: dict[str, AuthorCommunity],
) -> CommunityReport:
    """The "map" step: one short, countable summary of one community."""
    task_counter: Counter[str] = Counter()
    method_counter: Counter[str] = Counter()
    years: list[int] = []
    for paper in papers:
        task_counter.update(paper.tasks)
        method_counter.update(paper.methods)
        if paper.year is not None:
            years.append(paper.year)

    members = [
        membership for membership in author_communities.values() if membership.community_id == community_id
    ]
    members.sort(key=lambda membership: (-membership.pagerank, membership.name))
    central_authors = [membership.name for membership in members[:3]]

    paper_ids = sorted(paper.paper_id for paper in papers)
    return CommunityReport(
        community_id=community_id,
        author_count=len(members),
        paper_ids=paper_ids,
        year_from=min(years) if years else None,
        year_to=max(years) if years else None,
        top_tasks=_top_counts(task_counter, 3, MIN_COMMUNITY_LABEL_PAPERS),
        top_methods=_top_counts(method_counter, 3, MIN_COMMUNITY_LABEL_PAPERS),
        central_authors=central_authors,
    )


def _trend_stats(papers: list[CorpusPaper], theme_names: list[str], years: list[int]) -> list[TrendStat]:
    papers_by_year: Counter[int] = Counter(paper.year for paper in papers if paper.year is not None)
    stats: list[TrendStat] = []
    first_year = years[0]
    last_year = years[-1]
    for name in theme_names:
        counts_by_year: dict[int, int] = {year: 0 for year in years}
        for paper in papers:
            if paper.year is not None and name in paper.tasks:
                counts_by_year[paper.year] += 1
        first_share = counts_by_year[first_year] / papers_by_year[first_year]
        last_share = counts_by_year[last_year] / papers_by_year[last_year]
        stats.append(
            TrendStat(
                name=name,
                counts_by_year=counts_by_year,
                share_change=round((last_share - first_share) * 100, 1),
            )
        )
    return stats

# --- Answer ------------------------------------------------------------------------------


def _year_span(year_from: int | None, year_to: int | None) -> str:
    if year_from is None or year_to is None:
        return "không rõ năm"
    if year_from == year_to:
        return str(year_from)
    return f"{year_from}–{year_to}"


def _names_with_counts(items: list[tuple[str, int]]) -> str:
    parts = [f"{name} ({count})" for name, count in items]
    return ", ".join(parts) if parts else "chưa có nhãn"


def _themes_section(overview: CorpusOverview) -> list[str]:
    lines = [
        "Chủ đề chính (theo nhãn Task, đếm số bài; độ phủ = số cộng đồng lớn có làm chủ đề này):"
    ]
    if not overview.themes:
        lines.append("- Corpus chưa có nhãn Task nào để tổng hợp.")
        return lines
    for index, theme in enumerate(overview.themes, start=1):
        line = f"{index}. {theme.name}: {theme.paper_count} bài"
        if overview.large_community_count:
            line += f", có mặt ở {theme.community_count}/{overview.large_community_count} cộng đồng lớn"
        lines.append(line)
    if overview.topics:
        lines.append(f"Nhóm chủ đề thô (nhãn Topic): {_names_with_counts(overview.topics)}.")
    if overview.top_methods:
        lines.append(f"Phương pháp dùng nhiều nhất: {_names_with_counts(overview.top_methods)}.")
    return lines


def _communities_section(overview: CorpusOverview) -> list[str]:
    if not overview.communities:
        return [
            "Cộng đồng nghiên cứu: chưa có dữ liệu cộng đồng (thiếu snapshot Louvain offline), "
            "nên không tổng hợp theo cộng đồng."
        ]
    lines = [
        f"Cộng đồng nghiên cứu (Louvain trên mạng đồng tác giả; {overview.community_total} cộng đồng "
        f"có bài, chứa {overview.papers_in_communities}/{overview.paper_count} bài). "
        f"{len(overview.communities)} cộng đồng lớn nhất:"
    ]
    for report in overview.communities:
        size = f"{report.author_count} tác giả, {len(report.paper_ids)} bài"
        years = _year_span(report.year_from, report.year_to)
        focus_tasks = _names_with_counts(report.top_tasks)
        if not report.top_tasks:
            focus_tasks = f"chưa có chủ đề nào lặp lại ở {MIN_COMMUNITY_LABEL_PAPERS}+ bài"
        line = f"- Cộng đồng #{report.community_id} ({size}, {years}): tập trung vào {focus_tasks}"
        if report.top_methods:
            line += f"; phương pháp: {_names_with_counts(report.top_methods)}"
        if report.central_authors:
            line += f"; tác giả trung tâm: {', '.join(report.central_authors)}"
        lines.append(line + ".")
    return lines


def _trend_line(stat: TrendStat) -> str:
    by_year = ", ".join(f"{year}: {count}" for year, count in sorted(stat.counts_by_year.items()))
    sign = "+" if stat.share_change > 0 else ""
    return f"- {stat.name} ({by_year}; {sign}{stat.share_change} điểm %)"
