"""Hybrid retrieval templates: vector + full-text search over abstract chunks in one query."""

from __future__ import annotations

from graphrag.cypher_templates.base import WRITE_KEYWORDS, CypherTemplate, _read_only_template

# --- Hybrid retrieval (vector + full-text over abstract chunks) ---------------------------
# Not a QueryAction: these run only as the code-owned fallback in `graphrag.hybrid`, never as
# an LLM-selectable step. Both return the same row shape and the exact cosine similarity of
# every candidate, so the reranker scores vector and keyword hits on one scale.
VECTOR_INDEX_NAME = "nlpgraph_chunk_embedding"
FULLTEXT_INDEX_NAME = "nlpgraph_chunk_text"

_SEARCH_EXPANSION = """
WHERE c.scope_id = $vector_scope
MATCH (p:Paper)-[h:HAS_CHUNK]->(c)
WHERE p.scope_id = $scope AND h.scope_id = $vector_scope
OPTIONAL MATCH (p)-[ap:APPEARS_IN]->(v:Venue) WHERE ap.scope_id = $scope AND v.scope_id = $scope
OPTIONAL MATCH (a:Author)-[ar:FIRST_AUTHOR_OF|OTHER_AUTHOR_OF]->(p)
  WHERE a.scope_id = $scope AND ar.scope_id = $scope
WITH c, score, p, v, a, ar ORDER BY ar.position
WITH c, score, p, head(collect(v.name)) AS venue, collect(DISTINCT a.name) AS authors
RETURN c.id AS chunk_id, p.id AS paper_id, c.text AS text, p.title AS title, p.year AS year,
  p.source_url AS url, venue, authors[0..3] AS authors, size(authors) AS author_count,
  vector.similarity.cosine(c.embedding, $query_vector) AS similarity, score AS retrieval_score
ORDER BY retrieval_score DESC LIMIT $limit
"""


def _search_template(name: str, head: str, *required: str) -> CypherTemplate:
    lines = (head.strip() + "\n" + _SEARCH_EXPANSION.strip()).splitlines()
    cypher = "\n".join(line.rstrip() for line in lines)
    if WRITE_KEYWORDS.search(cypher):
        raise ValueError(f"write operation is forbidden in search template {name}")
    return CypherTemplate(action=name, cypher=cypher, required_params=frozenset(required))


SEARCH_TEMPLATES: dict[str, CypherTemplate] = {
    "vector_chunks": _search_template(
        "vector_chunks",
        f"CALL db.index.vector.queryNodes('{VECTOR_INDEX_NAME}', $k, $query_vector)"
        " YIELD node AS c, score",
        "query_vector",
        "k",
    ),
    "fulltext_chunks": _search_template(
        "fulltext_chunks",
        f"CALL db.index.fulltext.queryNodes('{FULLTEXT_INDEX_NAME}', $fulltext_query, {{limit: $k}})"
        " YIELD node AS c, score",
        "fulltext_query",
        "query_vector",
        "k",
    ),
}


# --- Hybrid retrieval as one query + traversal on the top-k only (gap 3) ------------------
# `hybrid_candidates` runs both index calls in ONE read query (UNION ALL inside CALL {}), like
# neo4j-graphrag's HybridCypherRetriever. Each row carries its `source` and the raw index score and
# joins only the paper title (needed for keyword coverage). Venue/authors/year/url are read by
# `hybrid_paper_metadata` for the ranked top papers only, not for every candidate.
_CANDIDATE_TAIL = """
WITH c, score, source
WHERE c.scope_id = $vector_scope
MATCH (p:Paper)-[h:HAS_CHUNK]->(c)
WHERE p.scope_id = $scope AND h.scope_id = $vector_scope
RETURN source, c.id AS chunk_id, p.id AS paper_id, c.text AS text, p.title AS title,
  vector.similarity.cosine(c.embedding, $query_vector) AS similarity, score AS retrieval_score
ORDER BY source, retrieval_score DESC, chunk_id
"""

HYBRID_TEMPLATES: dict[str, CypherTemplate] = {}
HYBRID_TEMPLATES["hybrid_candidates"] = _read_only_template(
    "hybrid_candidates",
    f"""
    CALL {{
      CALL db.index.vector.queryNodes('{VECTOR_INDEX_NAME}', $k, $query_vector) YIELD node AS c, score
      RETURN c, score, 'vector' AS source
      UNION ALL
      CALL db.index.fulltext.queryNodes('{FULLTEXT_INDEX_NAME}', $fulltext_query, {{limit: $k}})
      YIELD node AS c, score
      RETURN c, score, 'fulltext' AS source
    }}
    {_CANDIDATE_TAIL}
    """,
    "query_vector",
    "fulltext_query",
    "k",
)
# No keywords, or the combined query failed on the full-text side: vector candidates only.
HYBRID_TEMPLATES["hybrid_vector_candidates"] = _read_only_template(
    "hybrid_vector_candidates",
    f"""
    CALL db.index.vector.queryNodes('{VECTOR_INDEX_NAME}', $k, $query_vector) YIELD node AS c, score
    WITH c, score, 'vector' AS source
    {_CANDIDATE_TAIL}
    """,
    "query_vector",
    "k",
)
HYBRID_TEMPLATES["hybrid_paper_metadata"] = _read_only_template(
    "hybrid_paper_metadata",
    """
    UNWIND $paper_ids AS paper_id
    MATCH (p:Paper {id: paper_id})
    WHERE p.scope_id = $scope
    OPTIONAL MATCH (p)-[ap:APPEARS_IN]->(v:Venue) WHERE ap.scope_id = $scope AND v.scope_id = $scope
    WITH p, head(collect(v.name)) AS venue
    OPTIONAL MATCH (a:Author)-[ar:FIRST_AUTHOR_OF|OTHER_AUTHOR_OF]->(p)
      WHERE a.scope_id = $scope AND ar.scope_id = $scope
    WITH p, venue, a, ar ORDER BY ar.position
    WITH p, venue, collect(DISTINCT a.name) AS authors
    RETURN p.id AS paper_id, p.year AS year, p.source_url AS url, venue,
      authors[0..3] AS authors, size(authors) AS author_count
    ORDER BY paper_id
    """,
    "paper_ids",
)
