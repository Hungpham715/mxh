"""Global (corpus-level) questions: detection, community map/reduce, and fake-mode answers."""

from pathlib import Path

import pytest

from graphrag.corpus_overview import (
    AuthorCommunity,
    CorpusPaper,
    assign_paper_community,
    build_overview,
    compose_overview_answer,
    detect_global_question,
    load_author_communities,
    overview_facts,
)
from graphrag.cypher_templates import GLOBAL_TEMPLATES, WRITE_KEYWORDS
from graphrag.factory import build_dependencies
from graphrag.graph.base import GraphQueryResult
from graphrag.models import ChatRequest, EntityMention
from graphrag.settings import Settings


@pytest.fixture
def dependencies():
    return build_dependencies(Settings())


def _paper(paper_id: str, year: int, authors: list[str], tasks: list[str]) -> CorpusPaper:
    return CorpusPaper(
        paper_id=paper_id,
        title=f"Title {paper_id}",
        year=year,
        url=f"https://example.org/{paper_id}",
        author_ids=authors,
        topics=[],
        tasks=tasks,
        methods=[],
    )


def _community(community_id: str, name: str, pagerank: float = 0.1) -> AuthorCommunity:
    return AuthorCommunity(community_id=community_id, name=name, pagerank=pagerank)


# --- Detection -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "focus"),
    [
        ("Các chủ đề nghiên cứu chính trong toàn bộ corpus là gì?", "themes"),
        ("What are the main themes across these papers?", "themes"),
        (
            "Tổng quan corpus: có những cộng đồng nghiên cứu nào và mỗi cộng đồng tập trung vào gì?",
            "communities",
        ),
        ("Xu hướng nghiên cứu nổi bật của toàn bộ kho bài báo theo năm là gì?", "trends"),
        (
            "Nhìn chung các nhóm nghiên cứu trong kho dữ liệu này tập trung vào những hướng nào?",
            "communities",
        ),
        ("Which research directions dominate the whole corpus and how did they change?", "trends"),
    ],
)
def test_global_questions_are_detected_with_their_focus(question: str, focus: str) -> None:
    assert detect_global_question(question, []) == focus


@pytest.mark.parametrize(
    "question",
    [
        "Phương pháp nào được dùng nhiều nhất?",
        "Top tác giả có nhiều đồng tác giả nhất trong mạng",
        "Tóm tắt nội dung bài báo đó",
        "Thời tiết hôm nay thế nào?",
        "An Nguyen có những đồng tác giả nào?",
    ],
)
def test_local_and_ranking_questions_are_not_global(question: str) -> None:
    assert detect_global_question(question, []) is None


def test_a_named_entity_keeps_the_question_local() -> None:
    question = "Các chủ đề chính trong các bài báo của An Nguyen trong toàn bộ corpus?"
    mentions = [EntityMention(text="An Nguyen", type="Author")]
    assert detect_global_question(question, mentions) is None


def test_a_generic_catalog_word_does_not_block_a_global_question() -> None:
    # Observed live: a Method node is literally named "research".
    question = "What are the main research themes across the papers in this corpus?"
    mentions = [EntityMention(text="research", type="Method")]
    assert detect_global_question(question, mentions) == "themes"


# --- Map / reduce --------------------------------------------------------------------------


def test_paper_goes_to_the_community_of_most_of_its_authors() -> None:
    communities = {
        "a": _community("7", "A"),
        "b": _community("7", "B"),
        "c": _community("2", "C"),
    }
    assert assign_paper_community(_paper("p", 2024, ["a", "b", "c"], []), communities) == "7"
    # Tie: the lowest numeric id wins ("2" before "10").
    tied = {"a": _community("10", "A"), "c": _community("2", "C")}
    assert assign_paper_community(_paper("p", 2024, ["a", "c"], []), tied) == "2"
    assert assign_paper_community(_paper("p", 2024, ["nobody"], []), tied) is None


def test_overview_ranks_themes_by_papers_and_community_breadth() -> None:
    communities = {
        "a1": _community("0", "Alice", 0.9),
        "a2": _community("0", "Anh", 0.5),
        "b1": _community("1", "Bao", 0.4),
    }
    papers = [
        _paper("p1", 2023, ["a1"], ["Reasoning"]),
        _paper("p2", 2023, ["a2"], ["Reasoning", "Dialogue"]),
        _paper("p3", 2025, ["b1"], ["Reasoning"]),
        _paper("p4", 2025, ["b1"], ["Alignment"]),
        _paper("p5", 2025, ["unknown"], []),
    ]
    overview = build_overview(papers, communities)

    assert overview.paper_count == 5
    assert overview.task_labelled_papers == 4
    assert overview.community_total == 2
    assert overview.papers_in_communities == 4
    top = overview.themes[0]
    assert (top.name, top.paper_count, top.community_count) == ("Reasoning", 3, 2)
    largest = overview.communities[0]
    assert largest.community_id == "0"
    assert largest.central_authors == ["Alice", "Anh"]
    assert largest.top_tasks[0] == ("Reasoning", 2)


def test_trends_compare_first_and_last_year_shares(monkeypatch) -> None:
    monkeypatch.setattr("graphrag.corpus_overview.MIN_TREND_PAPERS", 2)
    papers = [
        _paper("p1", 2023, [], ["Old"]),
        _paper("p2", 2023, [], ["Old"]),
        _paper("p3", 2025, [], ["New"]),
        _paper("p4", 2025, [], ["New"]),
    ]
    overview = build_overview(papers, {})

    assert [stat.name for stat in overview.rising] == ["New"]
    assert overview.rising[0].share_change == 100.0
    assert [stat.name for stat in overview.falling] == ["Old"]


def test_answer_puts_the_asked_section_first_and_states_limits() -> None:
    papers = [_paper("p1", 2023, ["a"], ["Reasoning"]), _paper("p2", 2024, ["a"], ["Reasoning"])]
    overview = build_overview(papers, {"a": _community("0", "Alice")})

    trends_answer, values = compose_overview_answer(overview, "trends")
    themes_answer, _ = compose_overview_answer(overview, "themes")

    assert values == ["Reasoning"]
    assert trends_answer.index("Xu hướng theo năm") < trends_answer.index("Chủ đề chính")
    assert themes_answer.index("Chủ đề chính") < themes_answer.index("Xu hướng theo năm")
    assert "thiếu nhãn không có nghĩa" in themes_answer


def test_missing_communities_are_reported_not_guessed() -> None:
    overview = build_overview([_paper("p1", 2024, ["a"], ["Reasoning"])], {})
    answer, _ = compose_overview_answer(overview, "communities")
    assert "chưa có dữ liệu cộng đồng" in answer


def test_facts_carry_paper_citations() -> None:
    papers = [_paper("p1", 2024, ["a"], ["Reasoning"])]
    facts = overview_facts(build_overview(papers, {"a": _community("0", "Alice")}))
    predicates = {fact.predicate for fact in facts}
    assert predicates == {"CORPUS_THEME_TASK", "CORPUS_COMMUNITY"}
    assert all(fact.paper_ids == ["p1"] for fact in facts)


def test_load_author_communities_skips_isolated_authors(tmp_path: Path) -> None:
    metrics = tmp_path / "author_metrics.csv"
    metrics.write_text(
        "author_id,name,identity_status,degree,weighted_degree,pagerank,community,core_number\n"
        "a,Alice,verified,2,2,0.5,3,1\n"
        "b,Bob,verified,0,0,0.1,,0\n",
        encoding="utf-8",
    )
    communities = load_author_communities(metrics)
    assert communities == {"a": AuthorCommunity(community_id="3", name="Alice", pagerank=0.5)}
    assert load_author_communities(tmp_path / "missing.csv") == {}


def test_corpus_template_is_read_only_and_scoped() -> None:
    cypher = GLOBAL_TEMPLATES["corpus_papers"].cypher
    assert not WRITE_KEYWORDS.search(cypher)
    assert "p.scope_id = $scope" in cypher
    assert "$enrichment_scope" in cypher
    assert "LIMIT $limit" in cypher


# --- End to end (fake mode) ----------------------------------------------------------------


async def test_global_question_is_answered_from_the_whole_corpus(dependencies) -> None:
    _, _, workflow = dependencies
    response = await workflow.run(
        ChatRequest(question="Các chủ đề nghiên cứu chính trong toàn bộ corpus là gì?", debug=True)
    )

    assert response.status == "answered"
    assert response.complete
    assert response.retrieval_mode == "graph_global"
    assert response.parsed_intent == "corpus_overview"
    assert response.parse_source == "global_rules"
    assert response.iterations_used == 1
    assert response.llm_calls == 0
    assert sorted(response.answer_values) == ["Question Answering", "Safety Evaluation"]
    assert "4 bài" in response.answer
    assert "Cộng đồng #0" in response.answer
    assert {source.paper_id for source in response.sources} >= {"paper:rag", "paper:safety"}
    assert response.trace is not None
    assert [step.action for step in response.trace] == ["corpus_overview"]


async def test_entity_questions_still_use_the_normal_flow(dependencies) -> None:
    _, _, workflow = dependencies
    response = await workflow.run(ChatRequest(question="An Nguyen có những đồng tác giả nào?"))
    assert response.retrieval_mode == "graph"
    assert response.parsed_intent == "coauthors"


async def test_truncated_corpus_read_is_partial(dependencies, monkeypatch) -> None:
    _, repository, workflow = dependencies
    original = repository.corpus_papers

    async def capped(limit: int) -> GraphQueryResult:
        result = await original(limit)
        return GraphQueryResult(records=result.records[:2], truncated=True)

    monkeypatch.setattr(repository, "corpus_papers", capped)
    response = await workflow.run(ChatRequest(question="What are the main themes across these papers?"))
    assert response.status == "partial"
    assert response.stop_reason == "corpus_truncated"
    assert not response.complete


async def test_graph_error_is_explicit(dependencies, monkeypatch) -> None:
    _, repository, workflow = dependencies

    async def broken(limit: int) -> GraphQueryResult:
        raise ConnectionError("down")

    monkeypatch.setattr(repository, "corpus_papers", broken)
    response = await workflow.run(ChatRequest(question="What are the main themes across these papers?"))
    assert response.status == "error"
    assert response.stop_reason == "graph_error:ConnectionError"
    assert response.facts_count == 0


def test_one_off_labels_are_not_a_community_focus() -> None:
    communities = {"a": _community("0", "Alice")}
    papers = [
        _paper("p1", 2024, ["a"], ["Reasoning", "502"]),
        _paper("p2", 2024, ["a"], ["Reasoning"]),
    ]
    report = build_overview(papers, communities).communities[0]
    assert report.top_tasks == [("Reasoning", 2)]
