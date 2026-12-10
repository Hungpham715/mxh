"""Multi-hop questions: detection, path planning, and end-to-end answers in fake mode."""

import pytest

from graphrag.cypher_templates import HOP_TEMPLATES, WRITE_KEYWORDS
from graphrag.factory import build_dependencies
from graphrag.models import ChatRequest, EntityMention
from graphrag.multi_hop import HOP_EDGES, detect_multi_hop, shortest_path
from graphrag.settings import Settings

HUST = "Hanoi University of Science and Technology"
RAG_PAPER = "Graph Evidence for NLP"
VNU = "Vietnam National University"


@pytest.fixture
def dependencies():
    return build_dependencies(Settings())


def _mention(text: str, label: str) -> EntityMention:
    return EntityMention(text=text, type=label)


def _path_names(question: str, mentions: list[EntityMention]) -> list[list[str]] | None:
    plan = detect_multi_hop(question, mentions, max_steps=5)
    if plan is None:
        return None
    return [[edge.name for edge in path] for path in plan.paths]


# --- Templates -----------------------------------------------------------------------------


def test_every_hop_edge_has_a_read_only_template() -> None:
    for edge in HOP_EDGES:
        template = HOP_TEMPLATES[edge.name]
        assert not WRITE_KEYWORDS.search(template.cypher)
        assert "$scope" in template.cypher
        assert "UNWIND $from_ids" in template.cypher


# --- Path planning -------------------------------------------------------------------------


def test_shortest_path_covers_required_intermediate_types() -> None:
    path = shortest_path("Method", "Institution", {"Author", "Paper"}, max_steps=4)
    assert path is not None
    assert [edge.name for edge in path] == ["method_to_paper", "paper_to_author", "author_to_institution"]


def test_shortest_path_respects_step_budget() -> None:
    assert shortest_path("Method", "Institution", set(), max_steps=2) is None


@pytest.mark.parametrize(
    ("question", "mentions", "expected"),
    [
        (
            "Tác giả của những bài dùng phương pháp GraphRAG thuộc những cơ quan nào?",
            [_mention("GraphRAG", "Method")],
            [["method_to_paper", "paper_to_author", "author_to_institution"]],
        ),
        (
            "Những tác giả của bài Graph Evidence for NLP còn viết những bài nào khác?",
            [_mention("Graph Evidence for NLP", "Paper")],
            [["paper_to_author", "author_to_paper"]],
        ),
        (
            "Các bài của Binh Tran được đánh giá trên những bộ dữ liệu nào?",
            [_mention("Binh Tran", "Author")],
            [["author_to_paper", "paper_to_dataset"]],
        ),
        (
            "Các đồng tác giả của An Nguyen đã dùng những phương pháp nào?",
            [_mention("An Nguyen", "Author")],
            [["author_to_coauthor", "author_to_paper", "paper_to_method"]],
        ),
        # "cộng tác với" names coauthors (missed by the blind2 wording check).
        (
            "Các cơ quan nào có người từng cộng tác với tác giả bài Graph Evidence for NLP?",
            [_mention(RAG_PAPER, "Paper")],
            [["paper_to_author", "author_to_coauthor", "author_to_institution"]],
        ),
        (
            "Which institutions are the authors of papers using GraphRAG affiliated with?",
            [_mention("GraphRAG", "Method")],
            [["method_to_paper", "paper_to_author", "author_to_institution"]],
        ),
        # "who" inside the sentence is a relative pronoun, not the asked-for type.
        (
            "Show me the institutions of authors who wrote papers using GraphRAG.",
            [_mention("GraphRAG", "Method")],
            [["method_to_paper", "paper_to_author", "author_to_institution"]],
        ),
        # A request without "nào".
        (
            "Cho mình danh sách cơ quan của tác giả bài Graph Evidence for NLP",
            [_mention(RAG_PAPER, "Paper")],
            [["paper_to_author", "author_to_institution"]],
        ),
        (
            "Mấy bài có dùng GraphRAG là của những trường/viện nào vậy?",
            [_mention("GraphRAG", "Method")],
            [["method_to_paper", "paper_to_author", "author_to_institution"]],
        ),
        (
            "Bài nào vừa dùng phương pháp GraphRAG vừa được đánh giá trên NLPGraph Bench?",
            [_mention("NLPGraph Bench", "Dataset"), _mention("GraphRAG", "Method")],
            [["dataset_to_paper"], ["method_to_paper"]],
        ),
    ],
)
def test_detects_multi_hop_paths(question, mentions, expected) -> None:
    assert _path_names(question, mentions) == expected


@pytest.mark.parametrize(
    ("question", "mentions"),
    [
        # One graph step: the existing catalog intents answer these.
        ("Bài Graph Evidence for NLP sử dụng phương pháp nào?", [_mention(RAG_PAPER, "Paper")]),
        ("Những bài nào sử dụng phương pháp GraphRAG?", [_mention("GraphRAG", "Method")]),
        ("An Nguyen thuộc cơ quan nào?", [_mention("An Nguyen", "Author")]),
        # Citations have no hop template.
        ("Bài Graph Evidence for NLP trích dẫn những bài nào?", [_mention(RAG_PAPER, "Paper")]),
        # Dedicated multi-step templates keep their own path.
        ("Các đồng tác giả của An Nguyen thuộc cơ quan nào?", [_mention("An Nguyen", "Author")]),
        (
            "An Nguyen và Binh Tran có những bài nào chung?",
            [_mention("An Nguyen", "Author"), _mention("Binh Tran", "Author")],
        ),
        # No asked-for type ("which ...?"): not a question this module can plan.
        ("Cho mình xem các bài của An Nguyen, kèm cơ quan theo từng bài.", [_mention("An Nguyen", "Author")]),
        # No catalog anchor.
        ("Tác giả của các bài về LLM thuộc cơ quan nào?", []),
        # Regressions found on the real eval sets: context words are not hops.
        ("An Nguyen làm việc ở cơ quan nào theo các bài báo?", [_mention("An Nguyen", "Author")]),
        ("Ai từng cùng đứng tên bài báo với An Nguyen?", [_mention("An Nguyen", "Author")]),
        (
            "Furu Wei có các công trình nào, và thông tin cơ quan đi kèm là gì?",
            [_mention("Furu Wei", "Author")],
        ),
        ("Venue của công trình Graph Evidence for NLP là gì?", [_mention(RAG_PAPER, "Paper")]),
        # A catalog name found only inside other words ("examp|le xu|ất") is not an anchor.
        (
            "Bài Graph Evidence for NLP xuất hiện ở venue nào?",
            [_mention(RAG_PAPER, "Paper"), _mention("Nlp xu", "Author")],
        ),
        # "công bố ở đâu" asks for the venue (one step), not where the authors work.
        ("Bài Graph Evidence for NLP được công bố ở đâu vậy?", [_mention(RAG_PAPER, "Paper")]),
        # "nhóm nghiên cứu nào đứng sau bài X" asks for the authors (one step).
        ("Nhóm nghiên cứu nào đứng sau bài Graph Evidence for NLP?", [_mention(RAG_PAPER, "Paper")]),
        # "hợp tác với tổ chức nào" is institution collaboration (dedicated template).
        (
            "Hanoi University of Science and Technology hợp tác với tổ chức nào trong corpus?",
            [_mention(HUST, "Institution")],
        ),
        # "trong tập dữ liệu" means "in this corpus", not a Dataset hop.
        ("Hãy liệt kê các công trình của An Nguyen trong tập dữ liệu.", [_mention("An Nguyen", "Author")]),
        # Only part of an unmatched paper title matched the catalog (as a Method).
        (
            "Bài GraphRAG Pipelines for Biomedical QA có danh sách tác giả nào?",
            [_mention("GraphRAG", "Method")],
        ),
    ],
)
def test_does_not_take_over_other_questions(question, mentions) -> None:
    assert _path_names(question, mentions) is None


def test_words_inside_an_anchor_title_are_not_type_words() -> None:
    # "Paths" in the title must not be read as a Venue/Paper type word or an unsupported "path".
    question = "Những tác giả của bài Neural Translation Paths còn viết những bài nào khác?"
    mentions = [_mention("Neural Translation Paths", "Paper")]
    assert _path_names(question, mentions) == [["paper_to_author", "author_to_paper"]]


# --- End to end (fake graph + fake LLM) ---------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "expected_values"),
    [
        ("Tác giả của những bài dùng phương pháp GraphRAG thuộc những cơ quan nào?", [HUST, VNU]),
        (
            "Những tác giả của bài Graph Evidence for NLP còn viết những bài nào khác?",
            ["Neural Translation Paths", "Safe Language Models"],
        ),
        ("Các bài của Binh Tran được đánh giá trên những bộ dữ liệu nào?", ["NLPGraph Bench", "SafetyBench"]),
        (
            "Các đồng tác giả của An Nguyen đã dùng những phương pháp nào trong các bài của họ?",
            ["GraphRAG", "Qwen"],
        ),
        # Affiliations are kept only on the chain's paper: Binh and Linh are at VNU on other papers.
        ("Tác giả của bài Safe Language Models thuộc cơ quan nào?", [HUST]),
        # Institution -> Author -> Paper keeps papers written AT the institution: Binh is at VNU on
        # Graph Evidence for NLP only, so Qwen (Safe Language Models, written at HUST) is excluded.
        (
            "Các tác giả thuộc cơ quan Vietnam National University đã dùng những phương pháp nào?",
            ["GraphRAG"],
        ),
        # Coauthors' affiliations are NOT restricted to the anchor paper (An Nguyen has no
        # affiliation on Neural Translation Paths but is HUST on another paper).
        (
            "Những đồng tác giả của các tác giả bài Neural Translation Paths thuộc những cơ quan nào?",
            [HUST, VNU],
        ),
    ],
)
async def test_chain_questions_are_answered_from_the_graph(dependencies, question, expected_values) -> None:
    _, _, workflow = dependencies
    response = await workflow.run(ChatRequest(question=question, debug=True))

    assert response.status == "answered"
    assert response.retrieval_mode == "graph_multi_hop"
    assert response.parsed_intent == "multi_hop"
    assert sorted(response.answer_values) == sorted(expected_values)
    for value in expected_values:
        assert value in response.answer
    assert response.sources
    assert response.trace is not None
    assert len(response.trace) >= 2
    assert all(step.action.startswith("hop:") for step in response.trace)
    assert response.iterations_used == len(response.trace)


@pytest.mark.asyncio
async def test_answer_is_direct_while_evidence_stays_in_response(dependencies) -> None:
    _, _, workflow = dependencies
    question = "Tác giả của những bài dùng phương pháp GraphRAG thuộc những cơ quan nào?"
    response = await workflow.run(ChatRequest(question=question))

    assert "Có 2 cơ quan" in response.answer
    assert HUST in response.answer
    assert "Em đã đi theo chuỗi" not in response.answer
    assert "— qua:" not in response.answer
    assert [source.paper_id for source in response.sources] == ["paper:rag"]


@pytest.mark.asyncio
async def test_intersection_question(dependencies) -> None:
    _, _, workflow = dependencies
    question = "Bài nào vừa dùng phương pháp GraphRAG vừa được đánh giá trên NLPGraph Bench?"
    response = await workflow.run(ChatRequest(question=question, debug=True))

    assert response.status == "answered"
    assert response.stop_reason == "multi_hop_intersection"
    assert response.answer_values == ["Graph Evidence for NLP"]


@pytest.mark.asyncio
async def test_intersection_with_an_anchor_two_steps_away(dependencies) -> None:
    _, _, workflow = dependencies
    question = f"Bài nào dùng phương pháp Qwen có tác giả thuộc cơ quan {HUST}?"
    response = await workflow.run(ChatRequest(question=question, debug=True))

    assert response.status == "answered"
    assert response.stop_reason == "multi_hop_intersection"
    assert response.answer_values == ["Safe Language Models"]
    assert response.trace is not None
    actions = sorted(step.action for step in response.trace)
    assert actions == ["hop:author_to_paper", "hop:institution_to_author", "hop:method_to_paper"]


@pytest.mark.asyncio
async def test_empty_intersection_is_not_found(dependencies) -> None:
    _, _, workflow = dependencies
    question = "Bài nào vừa dùng phương pháp GraphRAG vừa được đánh giá trên SafetyBench?"
    response = await workflow.run(ChatRequest(question=question))

    assert response.status == "not_found"
    assert response.answer_values == []
    assert response.sources == []


@pytest.mark.asyncio
async def test_broken_chain_answers_without_exposing_walk_steps(dependencies) -> None:
    _, _, workflow = dependencies
    # Solo Parsing Study's only author has no affiliation recorded on that paper.
    question = "Tác giả của bài Solo Parsing Study thuộc cơ quan nào?"
    response = await workflow.run(ChatRequest(question=question))

    assert response.status == "not_found"
    assert response.stop_reason == "multi_hop_broken_chain"
    assert "Không tìm thấy cơ quan" in response.answer
    assert "bước 2" not in response.answer


@pytest.mark.asyncio
async def test_single_hop_question_keeps_the_catalog_intent(dependencies) -> None:
    _, _, workflow = dependencies
    response = await workflow.run(ChatRequest(question="Bài Graph Evidence for NLP sử dụng phương pháp nào?"))

    assert response.retrieval_mode == "graph"
    assert response.parsed_intent == "paper_methods"


# --- Join on a paper, then continue -----------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "expected_values"),
    [
        # An Nguyen's papers ∩ GraphRAG papers = Graph Evidence for NLP -> its datasets.
        (
            "Bài của tác giả An Nguyen dùng phương pháp GraphRAG được đánh giá trên những bộ dữ liệu nào?",
            ["NLPGraph Bench"],
        ),
        # Binh Tran's papers ∩ Qwen papers = Safe Language Models -> its OTHER authors.
        ("Bài của Binh Tran dùng phương pháp Qwen do những tác giả nào viết?", ["Linh Nguyen"]),
    ],
)
async def test_intersection_then_continue(dependencies, question, expected_values) -> None:
    _, _, workflow = dependencies
    response = await workflow.run(ChatRequest(question=question, debug=True))

    assert response.status == "answered"
    assert response.stop_reason == "multi_hop_intersection_chain"
    assert response.answer_values == expected_values
    assert response.sources


# --- Duplicate names --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_duplicate_name_asks_for_an_id_and_the_id_follow_up_is_answered(dependencies) -> None:
    _, _, workflow = dependencies
    question = "Các bài của Linh Nguyen được đánh giá trên những bộ dữ liệu nào?"
    ambiguous = await workflow.run(ChatRequest(question=question))

    assert ambiguous.status == "ambiguous"
    assert ambiguous.retrieval_mode == "graph_multi_hop"
    candidate_ids = {candidate.id for candidate in ambiguous.ambiguous_candidates}
    assert candidate_ids == {"author:linh-a", "author:linh-b"}
    assert "author:linh-a" in ambiguous.answer

    follow_up = "Các bài của author:linh-a được đánh giá trên những bộ dữ liệu nào?"
    answered = await workflow.run(ChatRequest(question=follow_up))
    assert answered.status == "answered"
    assert answered.answer_values == ["SafetyBench"]


# --- Long answers -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_long_answer_states_the_total_and_lists_one_page(dependencies) -> None:
    _, _, workflow = dependencies
    question = "Những tác giả của bài Graph Evidence for NLP còn viết những bài nào khác?"
    response = await workflow.run(ChatRequest(question=question, page_size=1))

    assert response.status == "partial"
    assert response.truncated is True
    assert "Có 2 bài báo" in response.answer
    assert "1/2" in response.answer
    assert len(response.answer_values) == 1


@pytest.mark.asyncio
async def test_two_nodes_with_the_same_name_are_listed_once(dependencies) -> None:
    _, _, workflow = dependencies
    # EMNLP papers: Safe Language Models (Binh, Linh A) and Solo Parsing Study (Linh B).
    response = await workflow.run(ChatRequest(question="Những tác giả nào có bài đăng ở venue EMNLP?"))

    assert response.status == "answered"
    assert response.answer_values == ["Binh Tran", "Linh Nguyen"]
    assert "Có 2 tác giả" in response.answer
