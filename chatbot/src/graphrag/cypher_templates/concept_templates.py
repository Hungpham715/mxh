"""Concept linking templates: vector seed papers -> their Task/Method/Dataset/Topic nodes."""

from __future__ import annotations

from graphrag.cypher_templates.base import CypherTemplate, _read_only_template
from graphrag.cypher_templates.hybrid_search import VECTOR_INDEX_NAME

# --- Concept linking (vector seed papers -> their graph concepts) -------------------------
# Code-owned, like the hybrid templates: find the papers whose abstracts are closest to the
# question, then read which Task/Method/Dataset/Topic nodes those papers connect to. The
# workflow uses the winning node as a normal graph entity for the catalog *_papers templates.

CONCEPT_TEMPLATES: dict[str, CypherTemplate] = {}
CONCEPT_TEMPLATES["seed_papers"] = _read_only_template(
    "seed_papers",
    f"""
    CALL db.index.vector.queryNodes('{VECTOR_INDEX_NAME}', $k, $query_vector)
    YIELD node AS c, score
    WHERE c.scope_id = $vector_scope
    MATCH (p:Paper)-[h:HAS_CHUNK]->(c)
    WHERE p.scope_id = $scope AND h.scope_id = $vector_scope
    WITH p, max(score) AS similarity
    RETURN p.id AS paper_id, p.title AS title, similarity
    ORDER BY similarity DESC, paper_id LIMIT $limit
    """,
    "query_vector",
    "k",
)

# Topic edges live in the base scope; Task/Method/Dataset edges in the enrichment scope.
# node_papers counts every paper on the same relationship type, so the caller can tell a
# specific concept (most of its papers are seeds) from a corpus-wide one.
CONCEPT_TEMPLATES["seed_paper_concepts"] = _read_only_template(
    "seed_paper_concepts",
    """
    UNWIND $paper_ids AS paper_id
    MATCH (p:Paper {id: paper_id})-[r:ADDRESSES_TASK|USES_METHOD|EVALUATED_ON|HAS_TOPIC]->(n)
    WHERE p.scope_id = $scope
      AND ((type(r) = 'HAS_TOPIC' AND r.scope_id = $scope AND n.scope_id = $scope)
        OR (type(r) <> 'HAS_TOPIC' AND r.scope_id = $enrichment_scope
            AND n.scope_id = $enrichment_scope))
    WITH n, type(r) AS relationship, collect(DISTINCT p.id) AS seed_paper_ids
    MATCH (q:Paper)-[r2]->(n)
    WHERE type(r2) = relationship AND q.scope_id = $scope AND r2.scope_id = n.scope_id
    RETURN n.id AS node_id, labels(n)[0] AS label, coalesce(n.name, n.title, n.id) AS name,
      seed_paper_ids, count(DISTINCT q) AS node_papers
    ORDER BY size(seed_paper_ids) DESC, node_id
    """,
    "paper_ids",
)

# Hybrid graph expansion: one row per (paper, edge, node), so each edge keeps its own quality
# fields. Task/Method/Dataset edges carry `confidence_band` (agreement / rule_high / rule_medium /
# llm_extracted) and `evidence_texts` (verbatim abstract sentences); HAS_TOPIC edges have neither.
# The relationship type is returned as `predicate`, so the caller never reads labels(n)[0].
# The cap is per paper ($per_paper_limit edges each, by node id): one paper with many edges can
# never push another paper's edges out of the result, as a single global LIMIT could.
PAPER_CONCEPT_EDGES_PER_PAPER = 50

CONCEPT_TEMPLATES["hybrid_paper_concepts"] = _read_only_template(
    "hybrid_paper_concepts",
    """
    UNWIND $paper_ids AS paper_id
    MATCH (p:Paper {id: paper_id})-[r:ADDRESSES_TASK|USES_METHOD|EVALUATED_ON|HAS_TOPIC]->(n)
    WHERE p.scope_id = $scope
      AND ((type(r) = 'HAS_TOPIC' AND r.scope_id = $scope AND n.scope_id = $scope)
        OR (type(r) <> 'HAS_TOPIC' AND r.scope_id = $enrichment_scope
            AND n.scope_id = $enrichment_scope))
    WITH p, r, n ORDER BY n.id
    WITH p, collect({rel: r, node: n})[0..$per_paper_limit] AS edges
    UNWIND edges AS edge
    WITH p, edge.rel AS r, edge.node AS n, type(edge.rel) AS predicate
    RETURN p.id AS paper_id, n.id AS node_id, predicate,
      coalesce(n.name, n.title, n.id) AS name,
      r.confidence_band AS confidence_band, r.evidence_texts AS evidence_texts,
      COUNT {
        MATCH (q:Paper)-[r2]->(n)
        WHERE type(r2) = predicate AND q.scope_id = $scope AND r2.scope_id = n.scope_id
      } AS node_papers
    ORDER BY paper_id, node_id
    """,
    "paper_ids",
    "per_paper_limit",
)
