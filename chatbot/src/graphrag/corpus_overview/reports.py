"""Global (corpus-level) questions: community-based summary of the whole corpus.

See the package facade for the full design note. Deterministic map/reduce counting;
every number in the answer stays verifiable against the graph.
"""

from __future__ import annotations

from collections import Counter

from graphrag.corpus_overview.detection import GlobalFocus
from graphrag.corpus_overview.limits import (
    MIN_COMMUNITY_LABEL_PAPERS,
    MIN_TREND_PAPERS,
)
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


def _themes_section(overview: CorpusOverview, year: int | None = None) -> list[str]:
    lines = [
        "Chủ đề chính (theo nhãn Task, đếm số bài; độ phủ = số cộng đồng lớn có làm chủ đề này):"
    ]
    if not overview.themes:
        lines.append("- Corpus chưa có nhãn Task nào để tổng hợp.")
        return lines
    for index, theme in enumerate(overview.themes, start=1):
        line = f"{index}. {theme.name}: {theme.paper_count} bài"
        if year is not None:
            line = f"{index}. {theme.name} (năm {year}: {theme.paper_count} bài)"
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


def _scope_name(year: int | None, domain: str | None) -> str:
    """"toàn corpus", "năm 2024", "mảng «RAG»", "mảng «RAG» năm 2024"."""
    parts: list[str] = []
    if domain is not None:
        parts.append(f"mảng «{domain}»")
    if year is not None:
        parts.append(f"năm {year}")
    if not parts:
        return "toàn corpus"
    return " ".join(parts)


def compose_overview_answer(
    overview: CorpusOverview,
    focus: GlobalFocus,
    year: int | None = None,
    domain: str | None = None,
) -> tuple[str, list[str]]:
    """Deterministic Vietnamese answer; the section the user asked about comes first.

    With a year or a sub-field, every number is computed on that subset only.
    """
    scope = _scope_name(year, domain)
    if overview.paper_count == 0:
        if year is None and domain is None:
            return "Không đọc được bài báo nào trong corpus nên không thể tổng hợp toàn cục.", []
        return f"Không có bài nào thuộc {scope} trong corpus nên không thể tổng hợp.", []

    header = f"Tổng quan {scope}: {overview.paper_count} bài"
    if overview.years and year is None:
        header += f" ({_year_span(overview.years[0], overview.years[-1])})"
    header += f", {overview.task_labelled_papers} bài có nhãn Task. "
    if year is None and domain is None:
        header += (
            "Câu hỏi toàn cục được trả lời bằng cách tổng hợp mọi bài và mọi cộng đồng, "
            "không chỉ vài bài gần nhất."
        )
    else:
        header += f"Mọi con số dưới đây chỉ tính trên các bài thuộc {scope}."

    sections = {
        "themes": _themes_section(overview, year),
        "communities": _communities_section(overview),
        "trends": _trends_section(overview),
    }
    order: list[GlobalFocus] = [focus]
    for name in ("themes", "communities", "trends"):
        if name != focus:
            order.append(name)  # type: ignore[arg-type]
    # One year has no trend to compare.
    if year is not None and focus != "trends":
        order.remove("trends")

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
