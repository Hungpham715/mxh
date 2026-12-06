"""Hybrid (vector + keyword) retrieval: fusion, rerank, Cypher guard, and workflow fallback."""

import pytest

from graphrag.cypher_templates import CONCEPT_TEMPLATES, SEARCH_TEMPLATES, WRITE_KEYWORDS
from graphrag.factory import build_dependencies
from graphrag.hybrid import (
    build_fulltext_query,
    concepts_to_records,
    extract_keywords,
    fuse_and_rerank,
    select_concepts,
    split_candidates,
)
from graphrag.intent_parser import IntentParser
from graphrag.llm.base import LLMResponse
from graphrag.models import ChatRequest
from graphrag.settings import Settings

# The fake bag-of-words embedder has a lower cosine scale than bge-m3; use a fake-scale floor.
FAKE_SETTINGS = Settings(hybrid_min_similarity=0.3)


class SequenceLLM:
    name = "scripted"

    def __init__(self, payloads: list[str], default: str) -> None:
        self.payloads = list(payloads)
        self.default = default

    async def generate(self, messages, *, temperature, max_tokens, json_mode):
        _ = messages, temperature, max_tokens, json_mode
        content = self.payloads.pop(0) if self.payloads else self.default
        return LLMResponse(content=content, model="scripted", provider=self.name)


def _topic_parse(topic: str) -> str:
    return (
        '{"route":"graph_qa","intent":"topic_papers",'
        f'"entities":[{{"text":"{topic}","type":"Topic"}}],'
        '"missing_fields":[],"filters":{"year_from":null,"year_to":null,"topic_id":null,'
        '"citation_direction":"both"},"requested_fields":[],"history_refs":[],'
        '"unsupported":false,"parse_source":"llm"}'
    )


def _row(chunk_id: str, paper_id: str, similarity_raw: float, text: str = "text") -> dict:
    return {
        "chunk_id": chunk_id,
        "paper_id": paper_id,
        "text": text,
        "title": f"Title {paper_id}",
        "year": 2024,
        "url": f"https://example.org/{paper_id}",
        "venue": "ACL",
        "authors": ["A"],
        "author_count": 1,
        "similarity": (1 + similarity_raw) / 2,
    }


def test_keywords_keep_ascii_terms_and_drop_vietnamese_and_stopwords() -> None:
    keywords = extract_keywords("Tìm bài báo về hallucination của LLM và GPT-4 trong machine translation")
    assert keywords == ["hallucination", "LLM", "GPT-4", "machine", "translation"]


def test_fulltext_query_escapes_lucene_operators() -> None:
    query = build_fulltext_query(["GPT-4", "a:b", "x)", 'say"hi'])
    assert query == '"GPT\\-4" OR "a\\:b" OR "x\\)" OR "say\\"hi"'
    assert build_fulltext_query([]) is None


def test_fulltext_query_quotes_uppercase_lucene_keywords() -> None:
    # Uppercase acronyms are kept as keywords, so NOT/AND/TO must never reach Lucene bare.
    keywords = extract_keywords("mô hình NOT dùng attention")
    assert keywords == ["NOT", "attention"]
    assert build_fulltext_query(keywords) == '"NOT" OR "attention"'
    assert build_fulltext_query(["AND", "TO"]) == '"AND" OR "TO"'


def test_fusion_keeps_best_chunk_per_paper_and_applies_similarity_floor() -> None:
    vector_rows = [
        _row("c1", "p1", 0.70),
        _row("c2", "p1", 0.60),
        _row("c3", "p2", 0.55),
        _row("c4", "p3", 0.10),
    ]
    hits = fuse_and_rerank(vector_rows, [], [], min_similarity=0.45, top_papers=5)
    assert [hit.paper_id for hit in hits] == ["p1", "p2"]
    assert hits[0].chunk_id == "c1"


def test_rerank_prefers_meaning_and_keyword_match_over_raw_rank() -> None:
    # Fulltext ranks c_kw first, vector ranks c_vec first; c_both appears in both lists.
    vector_rows = [_row("c_vec", "p1", 0.62), _row("c_both", "p2", 0.60, "uses retrieval augmentation")]
    fulltext_rows = [_row("c_kw", "p3", 0.30, "retrieval"), _row("c_both", "p2", 0.60)]
    reranked = fuse_and_rerank(vector_rows, fulltext_rows, ["retrieval"], min_similarity=0.0, top_papers=3)
    assert reranked[0].chunk_id == "c_both"
    assert reranked[0].sources == ["vector", "fulltext"]
    # The low-similarity keyword-only chunk is ranked last.
    assert reranked[-1].chunk_id == "c_kw"


def test_search_templates_are_read_only_and_scoped() -> None:
    for template in SEARCH_TEMPLATES.values():
        assert not WRITE_KEYWORDS.search(template.cypher)
        assert "c.scope_id = $vector_scope" in template.cypher
        assert "p.scope_id = $scope" in template.cypher
        assert "$limit" in template.cypher
        for parameter in template.required_params:
            assert f"${parameter}" in template.cypher
    assert WRITE_KEYWORDS.search("CALL db.index.vector.createNodeIndex('x')")
    assert WRITE_KEYWORDS.search("CALL db.index.fulltext.drop('x')")


@pytest.mark.asyncio
async def test_unknown_topic_falls_back_to_hybrid_search_with_passage() -> None:
    _, _, workflow = build_dependencies(FAKE_SETTINGS)
    question = "Bài báo nào về grounded answering over a research graph?"
    topic = "grounded answering over a research graph"
    workflow.parser = IntentParser(SequenceLLM([_topic_parse(topic), '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=question, debug=True))
    assert response.status == "answered"
    assert response.stop_reason == "hybrid_search"
    assert response.retrieval_mode == "hybrid"
    assert response.answer_values[0] == "Graph Evidence for NLP"
    # The verbatim abstract passage is injected into the answer and the citation evidence.
    passage = "grounded question answering over a research graph"
    assert passage in response.answer
    assert response.sources and passage in response.sources[0].evidence[0].sentence
    assert response.trace is not None and response.trace[-1].action == "hybrid_search"


@pytest.mark.asyncio
async def test_irrelevant_research_question_stays_not_found() -> None:
    _, _, workflow = build_dependencies(FAKE_SETTINGS)
    workflow.parser = IntentParser(
        SequenceLLM([_topic_parse("protein folding kinetics"), '{"route":"graph_qa"}'], default="{}")
    )
    response = await workflow.run(ChatRequest(question="Bài báo về protein folding kinetics?", debug=True))
    assert response.status == "not_found"
    assert response.retrieval_mode == "graph"


@pytest.mark.asyncio
async def test_hybrid_failure_is_explicit_and_keeps_graph_answer() -> None:
    _, _, workflow = build_dependencies(FAKE_SETTINGS)

    class BrokenEmbedder:
        name = "broken"

        async def embed(self, text: str) -> list[float]:
            raise RuntimeError("embedding model missing")

    workflow.hybrid.embedder = BrokenEmbedder()
    topic = "grounded answering over a research graph"
    workflow.parser = IntentParser(SequenceLLM([_topic_parse(topic), '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=f"Bài báo nào về {topic}?", debug=True))
    assert response.status == "not_found"
    assert response.trace is not None
    assert response.trace[-1].status == "error"
    assert response.trace[-1].detail == "hybrid_unavailable:RuntimeError"


def test_hybrid_can_be_disabled() -> None:
    _, _, workflow = build_dependencies(Settings(hybrid_search_enabled=False))
    assert workflow.hybrid is None


@pytest.mark.asyncio
async def test_whole_question_mistyped_as_paper_title_uses_hybrid_but_real_title_miss_does_not() -> None:
    _, _, workflow = build_dependencies(FAKE_SETTINGS)
    question = "Bài báo nào về grounded answering over a research graph?"
    payload = _topic_parse(question.rstrip("?")).replace('"type":"Topic"', '"type":"Paper"')
    payload = payload.replace("topic_papers", "paper_methods")
    workflow.parser = IntentParser(SequenceLLM([payload, '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=question, debug=True))
    assert response.retrieval_mode == "hybrid"

    _, _, workflow = build_dependencies(FAKE_SETTINGS)
    title = "Grounded Answering Over A Research Graph"
    payload = _topic_parse(title).replace('"type":"Topic"', '"type":"Paper"')
    payload = payload.replace("topic_papers", "paper_authors")
    workflow.parser = IntentParser(SequenceLLM([payload, '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=f"Ai là tác giả của {title}?", debug=True))
    assert response.status == "not_found"
    assert response.retrieval_mode == "graph"


# --- Graph expansion (docs/HYBRID_EXPANSION_PLAN.md) --------------------------------------


def _hits(*paper_ids: str) -> list:
    rows = [_row(f"c-{pid}", pid, 0.9 - 0.1 * i) for i, pid in enumerate(paper_ids)]
    return fuse_and_rerank(rows, [], [], min_similarity=0.0, top_papers=len(paper_ids))


def _edges(
    node_id: str,
    predicate: str,
    papers: list[str],
    node_papers: int,
    band: str | None = None,
    evidence: list[str] | None = None,
) -> list[dict]:
    """Rows shaped like the `hybrid_paper_concepts` template: one row per paper -> node edge."""
    return [
        {"paper_id": paper_id, "node_id": node_id, "predicate": predicate, "name": node_id.upper(),
         "confidence_band": band, "evidence_texts": evidence, "node_papers": node_papers}
        for paper_id in papers
    ]


def test_select_concepts_prefers_shared_then_specific_and_respects_limit() -> None:
    hits = _hits("p1", "p2")
    rows = [
        *_edges("topic:broad", "HAS_TOPIC", ["p1"], 500),
        *_edges("method:specific", "USES_METHOD", ["p1"], 3),
        *_edges("task:shared", "ADDRESSES_TASK", ["p1", "p2"], 40),
        *_edges("dataset:x", "EVALUATED_ON", ["p1"], 10),
        *_edges("venue:y", "APPEARS_IN", ["p1"], 1),  # unknown relationship is dropped
        *_edges("method:other", "USES_METHOD", ["not-a-hit"], 1),  # paper not in hits is ignored
    ]
    concepts = select_concepts(hits, rows, per_paper=3)
    p1 = [c.node_id for c in concepts if c.paper_id == "p1"]
    p2 = [c.node_id for c in concepts if c.paper_id == "p2"]
    assert p1 == ["task:shared", "method:specific", "dataset:x"]
    assert p2 == ["task:shared"]
    shared = next(c for c in concepts if c.node_id == "task:shared")
    assert shared.shared_by == 2 and shared.predicate == "ADDRESSES_TASK"
    assert select_concepts(hits, rows, per_paper=0) == []


def test_concept_records_keep_hit_score_predicate_and_source() -> None:
    hits = _hits("p1")
    edges = _edges("method:m", "USES_METHOD", ["p1"], 2, band="llm_extracted", evidence=["We use M."])
    concepts = select_concepts(hits, edges, per_paper=3)
    [record] = concepts_to_records(hits, concepts)
    assert record["subject_id"] == "p1" and record["object_id"] == "method:m"
    assert record["predicate"] == "USES_METHOD"
    assert record["value"]["score"] == hits[0].score
    assert record["value"]["sources"] == [
        {"paper_id": "p1", "title": "Title p1", "url": "https://example.org/p1"}
    ]
    # Edge quality reaches the fact: confidence for the reader, evidence for the citation.
    assert record["value"]["confidence_band"] == "llm_extracted"
    assert record["value"]["evidence_texts"] == ["We use M."]


def test_concept_display_marks_only_llm_extracted_edges() -> None:
    hits = _hits("p1")
    rows = [
        *_edges("method:a", "USES_METHOD", ["p1"], 2, band="llm_extracted"),
        *_edges("method:b", "USES_METHOD", ["p1"], 2, band="agreement"),
        *_edges("topic:c", "HAS_TOPIC", ["p1"], 2),
    ]
    shown = {c.node_id: c.display() for c in select_concepts(hits, rows, per_paper=3)}
    assert shown == {
        "method:a": "Method: METHOD:A (LLM trích)",
        "method:b": "Method: METHOD:B",
        "topic:c": "Topic: TOPIC:C",
    }


def test_hybrid_concept_template_returns_edge_quality() -> None:
    template = CONCEPT_TEMPLATES["hybrid_paper_concepts"]
    assert not WRITE_KEYWORDS.search(template.cypher)
    for field_name in ("confidence_band", "evidence_texts", "predicate", "node_papers"):
        assert f"AS {field_name}" in template.cypher
    assert "labels(n)" not in template.cypher
    assert "$per_paper_limit" in template.cypher and "$enrichment_scope" in template.cypher


@pytest.mark.asyncio
async def test_hybrid_answer_includes_graph_expansion() -> None:
    _, _, workflow = build_dependencies(FAKE_SETTINGS)
    question = "Bài báo nào về grounded answering over a research graph?"
    topic = "grounded answering over a research graph"
    workflow.parser = IntentParser(SequenceLLM([_topic_parse(topic), '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=question, debug=True))
    assert response.retrieval_mode == "hybrid"
    assert "Liên quan trong graph:" in response.answer
    assert "Task: Question Answering" in response.answer
    assert "Method: GraphRAG" in response.answer
    assert "Dataset: NLPGraph Bench" in response.answer
    assert response.trace is not None and "concepts=" in response.trace[-1].detail
    assert "concepts=0" not in response.trace[-1].detail


@pytest.mark.asyncio
async def test_hybrid_expansion_can_be_disabled() -> None:
    _, _, workflow = build_dependencies(Settings(hybrid_min_similarity=0.3, hybrid_concepts_per_paper=0))
    topic = "grounded answering over a research graph"
    workflow.parser = IntentParser(SequenceLLM([_topic_parse(topic), '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=f"Bài báo nào về {topic}?", debug=True))
    assert response.retrieval_mode == "hybrid"
    assert "Liên quan trong graph:" not in response.answer
    assert response.trace is not None and "concepts=0" in response.trace[-1].detail


@pytest.mark.asyncio
async def test_hybrid_expansion_failure_keeps_hits_and_is_explicit() -> None:
    _, _, workflow = build_dependencies(FAKE_SETTINGS)

    async def broken_paper_concept_edges(paper_ids):
        raise RuntimeError("concept query failed")

    workflow.hybrid.repository.paper_concept_edges = broken_paper_concept_edges
    topic = "grounded answering over a research graph"
    workflow.parser = IntentParser(SequenceLLM([_topic_parse(topic), '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=f"Bài báo nào về {topic}?", debug=True))
    assert response.status == "answered" and response.retrieval_mode == "hybrid"
    assert response.answer_values[0] == "Graph Evidence for NLP"
    assert "Liên quan trong graph:" not in response.answer
    assert response.trace is not None
    assert "expansion_error:RuntimeError" in response.trace[-1].detail


@pytest.mark.asyncio
async def test_fulltext_failure_keeps_vector_hits_and_is_explicit() -> None:
    _, _, workflow = build_dependencies(FAKE_SETTINGS)

    repository = workflow.hybrid.repository
    real_candidates = repository.hybrid_candidates

    async def candidates_with_broken_fulltext(query_vector, fulltext_query, k):
        # The combined (vector UNION full-text) query fails on Lucene; vector-only still works.
        if fulltext_query is not None:
            raise RuntimeError("lucene parse error")
        return await real_candidates(query_vector, None, k)

    repository.hybrid_candidates = candidates_with_broken_fulltext
    topic = "grounded answering over a research graph"
    workflow.parser = IntentParser(SequenceLLM([_topic_parse(topic), '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=f"Bài báo nào về {topic}?", debug=True))
    # Vector candidates alone still answer; the trace says full-text was lost and why.
    assert response.status == "answered" and response.retrieval_mode == "hybrid"
    assert response.answer_values[0] == "Graph Evidence for NLP"
    assert response.trace is not None
    detail = response.trace[-1].detail
    assert "fulltext=0" in detail and "fulltext_error:RuntimeError" in detail


@pytest.mark.asyncio
async def test_hybrid_expansion_labels_llm_edges_and_cites_their_evidence() -> None:
    _, _, workflow = build_dependencies(FAKE_SETTINGS)
    topic = "grounded answering over a research graph"
    workflow.parser = IntentParser(SequenceLLM([_topic_parse(topic), '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=f"Bài báo nào về {topic}?", debug=True))
    assert response.retrieval_mode == "hybrid"
    # Fake graph: the task edge is llm_extracted, the method edge is agreement.
    assert "Task: Question Answering (LLM trích)" in response.answer
    assert "Method: GraphRAG" in response.answer
    assert "Method: GraphRAG (LLM trích)" not in response.answer
    citation = next(source for source in response.sources if source.paper_id == "paper:rag")
    claims = {span.claim for span in citation.evidence}
    assert {"Question Answering", "GraphRAG", "NLPGraph Bench"} <= claims


# --- Hybrid supplement on the catalog path (HYBRID_SUPPLEMENT) -----------------------------

METHOD_QUESTION = "Graph Evidence for NLP dùng phương pháp gì?"


@pytest.mark.asyncio
async def test_catalog_answer_gets_hybrid_supplement_without_changing_catalog_result() -> None:
    _, _, workflow = build_dependencies(FAKE_SETTINGS)
    response = await workflow.run(ChatRequest(question=METHOD_QUESTION, debug=True))
    # The catalog answer stays the answer: same status, intent, mode and answer values.
    assert response.status == "answered"
    assert response.parsed_intent == "paper_methods"
    assert response.retrieval_mode == "graph"
    assert response.answer_values == ["GraphRAG"]
    # Hybrid ran after the catalog step and appended one labelled block with the passage.
    assert response.trace is not None
    assert [step.action for step in response.trace] == ["paper_methods", "hybrid_supplement"]
    assert response.trace[-1].status == "ok"
    assert "Tài liệu liên quan" in response.answer
    assert "grounded question answering over a research graph" in response.answer
    # The passage is cited like any other graph fact.
    citation = next(source for source in response.sources if source.paper_id == "paper:rag")
    assert any("grounded question answering" in span.sentence for span in citation.evidence)


@pytest.mark.asyncio
async def test_hybrid_supplement_without_hits_leaves_answer_unchanged() -> None:
    _, _, workflow = build_dependencies(FAKE_SETTINGS)
    response = await workflow.run(ChatRequest(question="Bài báo của An Nguyen", debug=True))
    assert response.status == "answered"
    assert response.trace is not None and response.trace[-1].action == "hybrid_supplement"
    assert response.trace[-1].status == "empty"
    assert "Tài liệu liên quan" not in response.answer


@pytest.mark.asyncio
async def test_hybrid_supplement_can_be_disabled() -> None:
    _, _, workflow = build_dependencies(Settings(hybrid_min_similarity=0.3, hybrid_supplement=False))
    response = await workflow.run(ChatRequest(question=METHOD_QUESTION, debug=True))
    assert response.trace is not None
    assert [step.action for step in response.trace] == ["paper_methods"]
    assert "Tài liệu liên quan" not in response.answer


@pytest.mark.asyncio
async def test_hybrid_supplement_failure_keeps_catalog_answer_and_is_explicit() -> None:
    _, _, workflow = build_dependencies(FAKE_SETTINGS)

    class BrokenEmbedder:
        name = "broken"

        async def embed(self, text: str) -> list[float]:
            raise RuntimeError("embedding model missing")

    workflow.hybrid.embedder = BrokenEmbedder()
    response = await workflow.run(ChatRequest(question=METHOD_QUESTION, debug=True))
    assert response.status == "answered"
    assert response.answer_values == ["GraphRAG"]
    assert response.trace is not None
    assert response.trace[-1].action == "hybrid_supplement"
    assert response.trace[-1].status == "error"
    assert response.trace[-1].detail == "hybrid_unavailable:RuntimeError"
    assert "Tài liệu liên quan" not in response.answer


@pytest.mark.asyncio
async def test_graph_error_skips_hybrid_supplement() -> None:
    _, repository, workflow = build_dependencies(FAKE_SETTINGS)

    async def broken_execute(step):
        raise RuntimeError("neo4j down")

    repository.execute = broken_execute
    response = await workflow.run(ChatRequest(question=METHOD_QUESTION, debug=True))
    assert response.status == "error"
    assert response.trace is not None
    assert all(step.action != "hybrid_supplement" for step in response.trace)

# --- Keyword floor for full-text candidates (gap 2) ----------------------------------------


def test_fulltext_chunk_below_cosine_floor_passes_by_keyword_coverage() -> None:
    vector_rows = [_row("c_vec", "p1", 0.70, "graph question answering")]
    # Exact keyword match, but cosine 0.20 is far below the 0.52 floor.
    fulltext_rows = [_row("c_kw", "p2", 0.20, "hallucination detection in machine translation")]
    keywords = ["hallucination", "machine", "translation"]
    hits = fuse_and_rerank(
        vector_rows, fulltext_rows, keywords, min_similarity=0.52, top_papers=5, min_keyword_coverage=0.6
    )
    assert [hit.paper_id for hit in hits] == ["p1", "p2"]
    assert hits[1].sources == ["fulltext"]
    # Keyword floor off (0): the old cosine-only behaviour drops the keyword-only chunk.
    hits = fuse_and_rerank(vector_rows, fulltext_rows, keywords, min_similarity=0.52, top_papers=5)
    assert [hit.paper_id for hit in hits] == ["p1"]


def test_keyword_floor_needs_two_matches_enough_coverage_and_a_fulltext_source() -> None:
    def kept(rows_vector: list, rows_fulltext: list, keywords: list[str]) -> list[str]:
        hits = fuse_and_rerank(
            rows_vector, rows_fulltext, keywords, min_similarity=0.52, top_papers=5, min_keyword_coverage=0.6
        )
        return [hit.paper_id for hit in hits]

    # One generic keyword is not enough, even at 100% coverage.
    assert kept([], [_row("c1", "p1", 0.10, "deep learning")], ["learning"]) == []
    # Two of five keywords (40%) is below the 60% coverage floor.
    keywords = ["graph", "neural", "network", "protein", "folding"]
    assert kept([], [_row("c2", "p2", 0.10, "graph neural")], keywords) == []
    # A vector-only chunk cannot use the keyword floor: it already lost on meaning.
    vector_only = [_row("c3", "p3", 0.10, "hallucination translation")]
    assert kept(vector_only, [], ["hallucination", "translation"]) == []


def test_hybrid_settings_pass_keyword_floor_to_retriever() -> None:
    _, _, workflow = build_dependencies(Settings(hybrid_min_keyword_coverage=0.75))
    assert workflow.hybrid.min_keyword_coverage == 0.75
    _, _, workflow = build_dependencies(Settings())
    assert workflow.hybrid.min_keyword_coverage == 0.6


# --- Per-paper cap on graph expansion (gap 5) ----------------------------------------------


def test_hybrid_concept_template_caps_edges_per_paper_not_globally() -> None:
    cypher = CONCEPT_TEMPLATES["hybrid_paper_concepts"].cypher
    assert "collect({rel: r, node: n})[0..$per_paper_limit]" in cypher
    assert "LIMIT" not in cypher
    assert "per_paper_limit" in CONCEPT_TEMPLATES["hybrid_paper_concepts"].required_params


@pytest.mark.asyncio
async def test_paper_concept_edges_cap_keeps_every_paper() -> None:
    _, repository, _ = build_dependencies(FAKE_SETTINGS)
    rows = await repository.paper_concept_edges(["paper:rag", "paper:safety"], per_paper_limit=2)
    per_paper: dict[str, int] = {}
    for row in rows:
        per_paper[row["paper_id"]] = per_paper.get(row["paper_id"], 0) + 1
    # Both papers keep their own 2 edges; a global cap of 4 sorted by paper id would have
    # returned only paper:rag's edges.
    assert per_paper == {"paper:rag": 2, "paper:safety": 2}

# --- Neo4j-style rankers: naive and linear (gap 1) ----------------------------------------


def _scored_row(chunk_id: str, paper_id: str, retrieval_score: float, similarity_raw: float = 0.6) -> dict:
    return {**_row(chunk_id, paper_id, similarity_raw), "retrieval_score": retrieval_score}


def _ranked_papers(ranker: str, alpha: float = 0.5) -> list[str]:
    # Vector scores 0.9 / 0.6 -> normalized 1.0 / 0.667. Full-text (Lucene) 2.0 / 8.0 -> 0.25 / 1.0.
    vector_rows = [_scored_row("c1", "p1", 0.9), _scored_row("c2", "p2", 0.6)]
    fulltext_rows = [_scored_row("c3", "p3", 8.0), _scored_row("c2", "p2", 2.0)]
    hits = fuse_and_rerank(
        vector_rows, fulltext_rows, [], min_similarity=0.0, top_papers=5, ranker=ranker, alpha=alpha
    )
    return [hit.paper_id for hit in hits]


def test_naive_ranker_takes_max_of_max_normalized_index_scores() -> None:
    # p1: max(1.0, 0) = 1.0; p3: max(0, 1.0) = 1.0; p2: max(0.667, 0.25) = 0.667. Ties by paper id.
    assert _ranked_papers("naive") == ["p1", "p3", "p2"]


def test_linear_ranker_weights_vector_by_alpha() -> None:
    # alpha = 1: vector only; p3 (full-text only) scores 0.
    assert _ranked_papers("linear", alpha=1.0) == ["p1", "p2", "p3"]
    # alpha = 0: full-text only; p1 (vector only) scores 0.
    assert _ranked_papers("linear", alpha=0.0) == ["p3", "p2", "p1"]
    # alpha = 0.5: p1 0.5, p2 0.5*0.667 + 0.5*0.25 = 0.458, p3 0.5.
    assert _ranked_papers("linear", alpha=0.5) == ["p1", "p3", "p2"]


def test_unknown_ranker_and_bad_alpha_are_rejected() -> None:
    with pytest.raises(ValueError):
        fuse_and_rerank([], [], [], min_similarity=0.0, top_papers=1, ranker="bm25")
    with pytest.raises(ValueError):
        fuse_and_rerank([], [], [], min_similarity=0.0, top_papers=1, alpha=1.5)


def test_hybrid_settings_pass_ranker_and_alpha_and_default_stays_rerank() -> None:
    _, _, workflow = build_dependencies(Settings())
    assert workflow.hybrid.ranker == "rerank"
    _, _, workflow = build_dependencies(Settings(hybrid_ranker="linear", hybrid_alpha=0.3))
    assert workflow.hybrid.ranker == "linear" and workflow.hybrid.alpha == 0.3


# --- One candidate query, traversal on the top papers only (gap 3) -------------------------


def test_hybrid_candidate_template_unions_both_indexes_without_metadata() -> None:
    from graphrag.cypher_templates import HYBRID_TEMPLATES

    combined = HYBRID_TEMPLATES["hybrid_candidates"].cypher
    assert "UNION ALL" in combined
    assert "db.index.vector.queryNodes" in combined and "db.index.fulltext.queryNodes" in combined
    for template in HYBRID_TEMPLATES.values():
        assert not WRITE_KEYWORDS.search(template.cypher)
        assert "$scope" in template.cypher
    for name in ("hybrid_candidates", "hybrid_vector_candidates"):
        cypher = HYBRID_TEMPLATES[name].cypher
        assert "AS source" in cypher and "AS retrieval_score" in cypher
        # Venue and authors are not joined before ranking any more.
        assert "APPEARS_IN" not in cypher and "Author" not in cypher
    metadata = HYBRID_TEMPLATES["hybrid_paper_metadata"].cypher
    assert "APPEARS_IN" in metadata and "FIRST_AUTHOR_OF" in metadata and "$paper_ids" in metadata


def test_split_candidates_orders_each_source_by_index_score() -> None:
    rows = [
        {"source": "fulltext", "chunk_id": "b", "retrieval_score": 1.0},
        {"source": "vector", "chunk_id": "a", "retrieval_score": 0.7},
        {"source": "fulltext", "chunk_id": "c", "retrieval_score": 3.0},
        {"source": "vector", "chunk_id": "d", "retrieval_score": 0.9},
    ]
    vector_rows, fulltext_rows = split_candidates(rows)
    assert [row["chunk_id"] for row in vector_rows] == ["d", "a"]
    assert [row["chunk_id"] for row in fulltext_rows] == ["c", "b"]


@pytest.mark.asyncio
async def test_search_uses_one_candidate_query_and_reads_metadata_for_hits_only() -> None:
    _, _, workflow = build_dependencies(FAKE_SETTINGS)
    repository = workflow.hybrid.repository
    calls: dict[str, list] = {"candidates": [], "metadata": [], "old": []}
    real_candidates = repository.hybrid_candidates
    real_metadata = repository.paper_metadata

    async def counted_candidates(query_vector, fulltext_query, k):
        calls["candidates"].append(fulltext_query)
        return await real_candidates(query_vector, fulltext_query, k)

    async def counted_metadata(paper_ids):
        calls["metadata"].append(list(paper_ids))
        return await real_metadata(paper_ids)

    async def old_path(*args, **kwargs):
        calls["old"].append(args)
        return []

    repository.hybrid_candidates = counted_candidates
    repository.paper_metadata = counted_metadata
    repository.vector_chunks = old_path
    repository.fulltext_chunks = old_path

    result = await workflow.hybrid.search("grounded answering over a research graph")
    assert len(calls["candidates"]) == 1 and calls["candidates"][0] is not None
    assert calls["old"] == []
    # Metadata is read once, for exactly the ranked hits (not for every candidate).
    assert calls["metadata"] == [[hit.paper_id for hit in result.hits]]
    hit = next(hit for hit in result.hits if hit.paper_id == "paper:rag")
    assert hit.venue == "ACL" and hit.year == 2024 and hit.authors[0] == "An Nguyen"


@pytest.mark.asyncio
async def test_metadata_failure_makes_hybrid_unavailable() -> None:
    _, _, workflow = build_dependencies(FAKE_SETTINGS)

    async def broken_metadata(paper_ids):
        raise RuntimeError("neo4j down")

    workflow.hybrid.repository.paper_metadata = broken_metadata
    topic = "grounded answering over a research graph"
    workflow.parser = IntentParser(SequenceLLM([_topic_parse(topic), '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=f"Bài báo nào về {topic}?", debug=True))
    # No hits are shown without their citation metadata; the failure is explicit.
    assert response.retrieval_mode != "hybrid"
    assert response.trace is not None
    assert any(step.detail == "hybrid_unavailable:RuntimeError" for step in response.trace)