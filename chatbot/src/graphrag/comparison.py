"""Comparison questions between two named entities (HotPotQA "comparison" style).

Why this module exists
----------------------
"Bài nào công bố sớm hơn: X hay Y?", "Ai có nhiều bài hơn: A hay B?" and "A và B có từng viết
chung bài nào không?" name two entities and ask for a comparison. Each catalog intent reads ONE
entity, so the LLM parser answered with facts about one of them (its authors, its abstract) and
never compared. The benchmark measured 0/26 on the first two shapes.

What it does
------------
1. `detect_comparison` (pure code, no LLM): two catalog mentions of the same type plus a
   comparison phrase.
2. `run_comparison`: one reviewed read-only catalog template per entity (PAPER_SUMMARY for the
   year, AUTHOR_PAPERS for the paper count and for papers written together).
   Shared papers are the intersection of both authors' AUTHOR_PAPERS, not the COAUTHORED_WITH
   edge: the benchmark found author pairs with a shared paper but no such edge, and a missing
   edge made the answer a confident, wrong "no".
3. `compose_comparison`: a deterministic answer that states both values and the winner.

Pattern classification: code-owned routing over trusted catalog names before the LLM parse is
a project convention (see multi_hop.py and corpus_overview.py). The phrase lists are a custom
choice for this corpus.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from graphrag.entity_linking import normalize_name
from graphrag.evidence import EvidenceNormalizer
from graphrag.graph.base import GraphRepository
from graphrag.models import EntityMention, GraphFact, LinkedEntity, QueryAction, QueryStep

ComparisonKind = Literal["earlier_paper", "more_papers", "shared_papers"]

# Matched on `normalize_name` text (lowercase, Vietnamese diacritics kept).
EARLIER_PATTERN = re.compile(
    r"(?<!\w)(?:sớm hơn|trước hơn|ra đời trước|công bố trước|xuất bản trước|earlier|first|older)(?!\w)"
)
MORE_PAPERS_PATTERN = re.compile(
    r"(?<!\w)(?:nhiều bài(?: báo)? hơn|công bố nhiều|more papers|more publications"
    r"|published more)(?!\w)"
)
SHARED_PATTERN = re.compile(
    r"(?<!\w)(?:viết chung|cùng viết|đồng tác giả|đều là tác giả"
    r"|co-authored|coauthored|written together)(?!\w)"
)

# Enough to count an author's papers exactly in this corpus (the most prolific has < 60).
AUTHOR_PAPER_LIMIT = 100


@dataclass(frozen=True)
class ComparisonPlan:
    kind: ComparisonKind
    anchors: tuple[EntityMention, EntityMention]


@dataclass
class ComparisonOutcome:
    status: Literal["answered", "partial", "not_found"]
    stop_reason: str
    answer: str
    values: list[str]
    facts: list[GraphFact]


def detect_comparison(question: str, catalog_mentions: list[EntityMention]) -> ComparisonPlan | None:
    """Return a plan when the question compares exactly two papers or two authors."""
    question_norm = normalize_name(question)
    papers = [mention for mention in catalog_mentions if mention.type == "Paper"]
    authors = [mention for mention in catalog_mentions if mention.type == "Author"]

    if len(papers) == 2 and not authors and EARLIER_PATTERN.search(question_norm):
        return ComparisonPlan(kind="earlier_paper", anchors=(papers[0], papers[1]))
    if len(authors) == 2 and not papers:
        if MORE_PAPERS_PATTERN.search(question_norm):
            return ComparisonPlan(kind="more_papers", anchors=(authors[0], authors[1]))
        if SHARED_PATTERN.search(question_norm):
            return ComparisonPlan(kind="shared_papers", anchors=(authors[0], authors[1]))
    return None


async def run_comparison(
    repository: GraphRepository, plan: ComparisonPlan, linked: list[LinkedEntity]
) -> tuple[list[QueryStep], list[GraphFact], bool]:
    """Run the catalog steps; returns (steps, facts, truncated)."""
    if plan.kind == "earlier_paper":
        steps = [_step(QueryAction.PAPER_SUMMARY, {"paper_id": entity.id}) for entity in linked]
    else:
        steps = [
            _step(QueryAction.AUTHOR_PAPERS, {"author_id": entity.id}, AUTHOR_PAPER_LIMIT)
            for entity in linked
        ]

    normalizer = EvidenceNormalizer()
    facts: list[GraphFact] = []
    truncated = False
    for step in steps:
        result = await repository.execute(step)
        truncated = truncated or result.truncated
        facts.extend(normalizer.normalize(result.records))
    return steps, facts, truncated


def _step(action: QueryAction, params: dict[str, object], limit: int = 1) -> QueryStep:
    return QueryStep(action=action, params=params, expected_fields=[], limit=limit)


def compose_comparison(
    plan: ComparisonPlan, linked: list[LinkedEntity], facts: list[GraphFact], truncated: bool
) -> ComparisonOutcome:
    if plan.kind == "earlier_paper":
        return _compose_earlier(linked, facts)
    if plan.kind == "more_papers":
        return _compose_more_papers(linked, facts, truncated)
    return _compose_shared(linked, facts, truncated)


def _compose_earlier(linked: list[LinkedEntity], facts: list[GraphFact]) -> ComparisonOutcome:
    years: dict[str, int] = {}
    for fact in facts:
        if fact.year is not None:
            years[fact.subject_id] = fact.year
    first, second = linked
    if first.id not in years or second.id not in years:
        return ComparisonOutcome(
            status="not_found",
            stop_reason="missing_year",
            answer="Graph không ghi năm công bố của một trong hai bài, nên không so sánh được.",
            values=[],
            facts=facts,
        )

    first_year = years[first.id]
    second_year = years[second.id]
    both = f"«{first.name}» ({first_year}) và «{second.name}» ({second_year})"
    if first_year == second_year:
        answer = (
            f"Hai bài cùng công bố năm {first_year}: {both}. "
            "Graph chỉ ghi năm nên không biết bài nào trước."
        )
        return ComparisonOutcome("answered", "sufficient", answer, [first.name, second.name], facts)

    earlier, earlier_year = (first, first_year) if first_year < second_year else (second, second_year)
    answer = (
        f"Bài công bố sớm hơn là «{earlier.name}» (năm {earlier_year}). "
        f"So sánh theo năm công bố: {both}."
    )
    return ComparisonOutcome("answered", "sufficient", answer, [earlier.name], facts)


def _compose_more_papers(
    linked: list[LinkedEntity], facts: list[GraphFact], truncated: bool
) -> ComparisonOutcome:
    counts = {entity.id: 0 for entity in linked}
    for fact in facts:
        if fact.subject_id in counts:
            counts[fact.subject_id] += 1
    first, second = linked
    first_count = counts[first.id]
    second_count = counts[second.id]
    both = f"{first.name}: {first_count} bài; {second.name}: {second_count} bài"
    status: Literal["answered", "partial"] = "partial" if truncated else "answered"
    if first_count == second_count:
        answer = f"Hai tác giả có số bài bằng nhau trong corpus ({both})."
        return ComparisonOutcome(status, "sufficient", answer, [first.name, second.name], facts)

    winner = first if first_count > second_count else second
    answer = f"{winner.name} có nhiều bài hơn trong corpus ({both})."
    return ComparisonOutcome(status, "sufficient", answer, [winner.name], facts)


def _compose_shared(
    linked: list[LinkedEntity], facts: list[GraphFact], truncated: bool
) -> ComparisonOutcome:
    """Papers in both authors' AUTHOR_PAPERS results (fact.object_id is the paper id)."""
    first, second = linked
    papers_of: dict[str, set[str]] = {first.id: set(), second.id: set()}
    titles_by_paper: dict[str, str] = {}
    for fact in facts:
        if fact.subject_id in papers_of and fact.object_id:
            papers_of[fact.subject_id].add(fact.object_id)
            titles_by_paper[fact.object_id] = fact.title or fact.object_id
    shared_ids = papers_of[first.id] & papers_of[second.id]
    titles = sorted(titles_by_paper[paper_id] for paper_id in shared_ids)
    shared_facts = [fact for fact in facts if fact.object_id in shared_ids]
    if not titles and truncated:
        answer = (
            f"Chưa kết luận được: danh sách bài của {first.name} hoặc {second.name} quá dài "
            "nên đã bị cắt, và trong phần đã đọc không có bài viết chung."
        )
        return ComparisonOutcome("partial", "incomplete", answer, [], facts)
    if not titles:
        answer = f"Không. Trong corpus, {first.name} và {second.name} không có bài báo nào viết chung."
        return ComparisonOutcome("answered", "sufficient", answer, [], facts)

    listed = "; ".join(titles)
    answer = f"Có. {first.name} và {second.name} đã viết chung {len(titles)} bài: {listed}."
    return ComparisonOutcome("answered", "sufficient", answer, titles, shared_facts)
