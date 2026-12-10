from graphrag.evidence import build_answer_graph
from graphrag.models import Citation, GraphFact, LinkedEntity


def test_answer_graph_uses_returned_facts_and_does_not_invent_search_edges():
    facts = [
        GraphFact(
            fact_id="edge-1", subject_id="author:an", predicate="AUTHORED",
            object_id="paper:rag", value={"name": "Graph Evidence for NLP"},
            paper_ids=["paper:rag"], claim_type="graph_fact",
        ),
        GraphFact(
            fact_id="search-1", subject_id="hybrid-search", predicate="SEMANTIC_MATCH",
            object_id="paper:safety", value={"name": "Safe Language Models"},
            claim_type="graph_fact",
        ),
    ]
    linked = [LinkedEntity(label="Author", id="author:an", name="An Nguyen", score=100)]
    citations = [Citation(paper_id="paper:rag", title="Graph Evidence for NLP", url="https://example.org/papers/rag")]

    graph = build_answer_graph(facts, linked, citations)

    assert [(node.id, node.name) for node in graph.nodes] == [
        ("author:an", "An Nguyen"), ("paper:rag", "Graph Evidence for NLP"),
        ("paper:safety", "Safe Language Models"),
    ]
    assert [(edge.source, edge.predicate, edge.target) for edge in graph.edges] == [
        ("author:an", "AUTHORED", "paper:rag")
    ]
    assert graph.truncated is False


def test_answer_graph_expands_path_without_claiming_endpoint_edge():
    fact = GraphFact(
        fact_id="path", subject_id="author:an", predicate="COAUTHOR_PATH",
        object_id="author:linh", claim_type="graph_fact",
        value={"author_ids": ["author:an", "author:binh", "author:linh"],
               "author_names": ["An", "Binh", "Linh"]},
    )
    graph = build_answer_graph([fact], [], [])
    assert [(edge.source, edge.target) for edge in graph.edges] == [
        ("author:an", "author:binh"), ("author:binh", "author:linh")
    ]
    assert all(edge.paper_ids == [] for edge in graph.edges)
