"""Concept linking: seed-paper voting, Cypher guard, and the workflow route before hybrid search."""

import pytest

from graphrag.concept_linking import choose_concept, select_seed_papers
from graphrag.cypher_templates import CONCEPT_TEMPLATES, WRITE_KEYWORDS
from graphrag.factory import build_dependencies
from graphrag.intent_parser import IntentParser
from graphrag.models import ChatRequest
from graphrag.settings import Settings
from tests.test_hybrid import SequenceLLM, _topic_parse

# The fake graph has 4 papers, so one shared paper is enough of a vote in fake mode.
CONCEPT_SETTINGS = Settings(hybrid_min_similarity=0.3, concept_min_similarity=0.3, concept_min_votes=1)
QUESTION = "Bài báo nào về grounded answering over a research graph?"
TOPIC = "grounded answering over a research graph"


def _paper(paper_id: str, raw_cosine: float) -> dict:
    return {"paper_id": paper_id, "title": paper_id, "similarity": (1 + raw_cosine) / 2}


def _concept(node_id: str, label: str, seeds: list[str], node_papers: int) -> dict:
    return {
        "node_id": node_id,
        "label": label,
        "name": node_id,
        "seed_paper_ids": seeds,
        "node_papers": node_papers,
    }


def test_seed_papers_respect_floor_and_limit() -> None:
    rows = [_paper("p3", 0.40), _paper("p1", 0.70), _paper("p2", 0.60)]
    assert select_seed_papers(rows, min_similarity=0.52, max_seeds=10) == ["p1", "p2"]
    assert select_seed_papers(rows, min_similarity=0.52, max_seeds=1) == ["p1"]


def test_specific_node_beats_corpus_wide_label() -> None:
    seeds = [f"p{index}" for index in range(10)]
    rows = [
        # Seven seeds share it, but it labels 328 papers: a corpus-wide topic, not the answer.
        _concept("topic:llm", "Topic", seeds[:7], 328),
        _concept("task:hallucination-detection", "Task", seeds[:6], 36),
        _concept("method:chatgpt", "Method", seeds[:2], 28),
    ]
    match, candidates = choose_concept(rows, len(seeds), min_votes=4, min_specificity=0.10)
    assert match is not None
    assert match.node_id == "task:hallucination-detection"
    assert match.votes == 6
    assert [candidate.node_id for candidate in candidates][0] == "topic:llm"


def test_weak_votes_choose_nothing() -> None:
    seeds = [f"p{index}" for index in range(10)]
    rows = [_concept("method:cot", "Method", seeds[:3], 35), _concept("task:math", "Task", seeds[:2], 19)]
    match, _ = choose_concept(rows, len(seeds), min_votes=4, min_specificity=0.10)
    assert match is None


def test_tie_prefers_task_label() -> None:
    rows = [_concept("dataset:x", "Dataset", ["p1"], 1), _concept("task:y", "Task", ["p1"], 1)]
    match, _ = choose_concept(rows, 1, min_votes=1, min_specificity=0.10)
    assert match is not None and match.label == "Task"


def test_concept_templates_are_read_only_and_scoped() -> None:
    for template in CONCEPT_TEMPLATES.values():
        assert not WRITE_KEYWORDS.search(template.cypher)
        assert "p.scope_id = $scope" in template.cypher
        for parameter in template.required_params:
            assert f"${parameter}" in template.cypher
    concepts = CONCEPT_TEMPLATES["seed_paper_concepts"].cypher
    assert "$enrichment_scope" in concepts
    assert "c.scope_id = $vector_scope" in CONCEPT_TEMPLATES["seed_papers"].cypher


@pytest.mark.asyncio
async def test_unlinked_topic_is_answered_from_graph_concept() -> None:
    _, _, workflow = build_dependencies(CONCEPT_SETTINGS)
    workflow.parser = IntentParser(SequenceLLM([_topic_parse(TOPIC), '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=QUESTION, debug=True))

    assert response.retrieval_mode == "graph_concept"
    assert response.parsed_intent == "task_papers"
    assert [entity.id for entity in response.linked_entities] == ["task:question-answering"]
    assert "Graph Evidence for NLP" in response.answer_values
    # The disclosure says how the node was chosen.
    assert response.answer.startswith("Graph không có tên khớp trực tiếp")
    assert "Question Answering" in response.answer
    actions = [step.action for step in response.trace or []]
    assert actions[0] == "concept_link"
    assert "task_papers" in actions
    assert "hybrid_search" not in actions


@pytest.mark.asyncio
async def test_out_of_scope_research_question_uses_graph_concept() -> None:
    _, _, workflow = build_dependencies(CONCEPT_SETTINGS)
    out_of_scope = (
        '{"route":"out_of_scope","intent":"unknown","entities":[],"missing_fields":[],'
        '"requested_fields":[],"history_refs":[],"unsupported":true,"parse_source":"llm"}'
    )
    workflow.parser = IntentParser(SequenceLLM([out_of_scope], default='{"route":"out_of_scope"}'))
    response = await workflow.run(ChatRequest(question=QUESTION, debug=True))
    assert response.retrieval_mode == "graph_concept"
    assert response.parsed_intent == "task_papers"


@pytest.mark.asyncio
async def test_no_clear_concept_keeps_hybrid_fallback() -> None:
    # Default votes (4) cannot be met by the 4-paper fake graph: behaviour stays hybrid.
    _, _, workflow = build_dependencies(Settings(hybrid_min_similarity=0.3))
    workflow.parser = IntentParser(SequenceLLM([_topic_parse(TOPIC), '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=QUESTION, debug=True))
    assert response.retrieval_mode == "hybrid"
    actions = [step.action for step in response.trace or []]
    assert actions == ["concept_link", "hybrid_search"]
    assert response.trace is not None and response.trace[0].status == "empty"


@pytest.mark.asyncio
async def test_concept_failure_is_explicit_and_falls_back_to_hybrid() -> None:
    _, _, workflow = build_dependencies(CONCEPT_SETTINGS)

    class BrokenEmbedder:
        name = "broken"

        async def embed(self, text: str) -> list[float]:
            raise RuntimeError("embedding model missing")

    workflow.concept_linker.embedder = BrokenEmbedder()
    workflow.parser = IntentParser(SequenceLLM([_topic_parse(TOPIC), '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=QUESTION, debug=True))
    assert response.retrieval_mode == "hybrid"
    assert response.trace is not None
    assert response.trace[0].status == "error"
    assert response.trace[0].detail == "concept_link_unavailable:RuntimeError"


def test_concept_linking_can_be_disabled() -> None:
    _, _, workflow = build_dependencies(Settings(concept_link_enabled=False))
    assert workflow.concept_linker is None
