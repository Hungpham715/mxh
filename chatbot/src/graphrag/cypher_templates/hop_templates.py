"""Multi-hop chain step templates walked by `graphrag.multi_hop`."""

from __future__ import annotations

from graphrag.cypher_templates.base import CypherTemplate, _read_only_template

# --- Multi-hop chain steps ----------------------------------------------------------------
# Code-owned, like the concept templates: `graphrag.multi_hop` walks a short path over the
# graph schema and runs one of these per step. Each template takes a LIST of node ids
# ($from_ids), so one step expands a whole frontier at once instead of one id per query.
# Every row has the standard fact shape (subject_id, predicate, object_id, value, ...) so the
# existing EvidenceNormalizer and build_citations work unchanged.

_HOP_FACT_TAIL = "null AS source_url, null AS year, null AS title"


def _hop_template(name: str, cypher: str) -> CypherTemplate:
    return _read_only_template(name, cypher, "from_ids")


HOP_TEMPLATES: dict[str, CypherTemplate] = {}

# $paper_ids (nullable): after Institution -> Author, keep only papers that evidence that
# affiliation, so "authors at institution X used ..." stays on papers written at X.
HOP_TEMPLATES["author_to_paper"] = _hop_template(
    "author_to_paper",
    f"""
    UNWIND $from_ids AS from_id
    MATCH (a:Author {{id: from_id}})-[r:FIRST_AUTHOR_OF|OTHER_AUTHOR_OF]->(p:Paper)
    WHERE a.scope_id = $scope AND r.scope_id = $scope AND p.scope_id = $scope
      AND ($paper_ids IS NULL OR p.id IN $paper_ids)
    RETURN from_id AS subject_id, 'HOP_AUTHOR_WROTE_PAPER' AS predicate, p.id AS object_id,
      {{name: p.title, sources: [{{paper_id: p.id, title: p.title, url: p.source_url}}]}} AS value,
      [p.id] AS paper_ids, {_HOP_FACT_TAIL}
    ORDER BY object_id, subject_id LIMIT $limit
    """,
)

HOP_TEMPLATES["paper_to_author"] = _hop_template(
    "paper_to_author",
    f"""
    UNWIND $from_ids AS from_id
    MATCH (a:Author)-[r:FIRST_AUTHOR_OF|OTHER_AUTHOR_OF]->(p:Paper {{id: from_id}})
    WHERE a.scope_id = $scope AND r.scope_id = $scope AND p.scope_id = $scope
    RETURN from_id AS subject_id, 'HOP_PAPER_WRITTEN_BY_AUTHOR' AS predicate, a.id AS object_id,
      {{name: a.name, sources: [{{paper_id: p.id, title: p.title, url: p.source_url}}]}} AS value,
      [p.id] AS paper_ids, {_HOP_FACT_TAIL}
    ORDER BY object_id, subject_id LIMIT $limit
    """,
)

HOP_TEMPLATES["author_to_coauthor"] = _hop_template(
    "author_to_coauthor",
    f"""
    UNWIND $from_ids AS from_id
    MATCH (a:Author {{id: from_id}})-[r:COAUTHORED_WITH]-(b:Author)
    WHERE a.scope_id = $scope AND r.scope_id = $scope AND b.scope_id = $scope
    OPTIONAL MATCH (p:Paper) WHERE p.id IN r.evidence_paper_ids AND p.scope_id = $scope
    WITH from_id, b, r, collect({{paper_id: p.id, title: p.title, url: p.source_url}}) AS sources
    RETURN from_id AS subject_id, 'HOP_COAUTHORED_WITH' AS predicate, b.id AS object_id,
      {{name: b.name, sources: sources}} AS value,
      r.evidence_paper_ids AS paper_ids, {_HOP_FACT_TAIL}
    ORDER BY object_id, subject_id LIMIT $limit
    """,
)

# $paper_ids (nullable): when the chain already passed through papers, keep only affiliations
# evidenced on those papers, so "authors of these papers -> institutions" stays on-topic.
HOP_TEMPLATES["author_to_institution"] = _hop_template(
    "author_to_institution",
    f"""
    UNWIND $from_ids AS from_id
    MATCH (a:Author {{id: from_id}})-[r:AFFILIATED_WITH]->(i:Institution)
    WHERE a.scope_id = $scope AND r.scope_id = $scope AND i.scope_id = $scope
    WITH from_id, i, [pid IN r.evidence_paper_ids WHERE $paper_ids IS NULL OR pid IN $paper_ids]
      AS evidence_ids
    WHERE size(evidence_ids) > 0
    OPTIONAL MATCH (p:Paper) WHERE p.id IN evidence_ids AND p.scope_id = $scope
    WITH from_id, i, evidence_ids, collect({{paper_id: p.id, title: p.title, url: p.source_url}})
      AS sources
    RETURN from_id AS subject_id, 'HOP_AUTHOR_AFFILIATED_WITH' AS predicate, i.id AS object_id,
      {{name: i.name, sources: sources}} AS value,
      evidence_ids AS paper_ids, {_HOP_FACT_TAIL}
    ORDER BY object_id, subject_id LIMIT $limit
    """,
)

HOP_TEMPLATES["institution_to_author"] = _hop_template(
    "institution_to_author",
    f"""
    UNWIND $from_ids AS from_id
    MATCH (a:Author)-[r:AFFILIATED_WITH]->(i:Institution {{id: from_id}})
    WHERE a.scope_id = $scope AND r.scope_id = $scope AND i.scope_id = $scope
    OPTIONAL MATCH (p:Paper) WHERE p.id IN r.evidence_paper_ids AND p.scope_id = $scope
    WITH from_id, a, r, collect({{paper_id: p.id, title: p.title, url: p.source_url}}) AS sources
    RETURN from_id AS subject_id, 'HOP_INSTITUTION_AFFILIATES_AUTHOR' AS predicate,
      a.id AS object_id, {{name: a.name, sources: sources}} AS value,
      r.evidence_paper_ids AS paper_ids, {_HOP_FACT_TAIL}
    ORDER BY object_id, subject_id LIMIT $limit
    """,
)


def _paper_link_hops(relationship: str, label: str, scope_param: str, predicate_word: str) -> None:
    """Register the two directions of one Paper -[relationship]-> label edge.

    `scope_param` is the parameter holding the edge/node scope: Method/Dataset/Task live in
    the enrichment scope, Topic/Venue in the base scope. `predicate_word` keeps the label in
    the predicate so EvidenceNormalizer attaches the right limitation note.
    """
    lower = label.lower()
    paper_to_node = f"paper_to_{lower}"
    node_to_paper = f"{lower}_to_paper"
    HOP_TEMPLATES[paper_to_node] = _hop_template(
        paper_to_node,
        f"""
        UNWIND $from_ids AS from_id
        MATCH (p:Paper {{id: from_id}})-[r:{relationship}]->(n:{label})
        WHERE p.scope_id = $scope AND r.scope_id = ${scope_param} AND n.scope_id = ${scope_param}
        RETURN from_id AS subject_id, 'HOP_PAPER_{predicate_word}' AS predicate, n.id AS object_id,
          {{name: n.name, evidence_texts: r.evidence_texts,
           sources: [{{paper_id: p.id, title: p.title, url: p.source_url}}]}} AS value,
          [p.id] AS paper_ids, {_HOP_FACT_TAIL}
        ORDER BY object_id, subject_id LIMIT $limit
        """,
    )
    HOP_TEMPLATES[node_to_paper] = _hop_template(
        node_to_paper,
        f"""
        UNWIND $from_ids AS from_id
        MATCH (p:Paper)-[r:{relationship}]->(n:{label} {{id: from_id}})
        WHERE p.scope_id = $scope AND r.scope_id = ${scope_param} AND n.scope_id = ${scope_param}
        RETURN from_id AS subject_id, 'HOP_{predicate_word}_OF_PAPER' AS predicate, p.id AS object_id,
          {{name: p.title, evidence_texts: r.evidence_texts,
           sources: [{{paper_id: p.id, title: p.title, url: p.source_url}}]}} AS value,
          [p.id] AS paper_ids, {_HOP_FACT_TAIL}
        ORDER BY object_id, subject_id LIMIT $limit
        """,
    )


_paper_link_hops("USES_METHOD", "Method", "enrichment_scope", "METHOD")
_paper_link_hops("EVALUATED_ON", "Dataset", "enrichment_scope", "DATASET")
_paper_link_hops("ADDRESSES_TASK", "Task", "enrichment_scope", "TASK")
_paper_link_hops("HAS_TOPIC", "Topic", "scope", "TOPIC")
_paper_link_hops("APPEARS_IN", "Venue", "scope", "VENUE")

# "Tác giả đầu tiên của bài X ...": only the FIRST_AUTHOR_OF edge.
HOP_TEMPLATES["paper_to_first_author"] = _hop_template(
    "paper_to_first_author",
    f"""
    UNWIND $from_ids AS from_id
    MATCH (a:Author)-[r:FIRST_AUTHOR_OF]->(p:Paper {{id: from_id}})
    WHERE a.scope_id = $scope AND r.scope_id = $scope AND p.scope_id = $scope
    RETURN from_id AS subject_id, 'HOP_PAPER_FIRST_AUTHOR' AS predicate, a.id AS object_id,
      {{name: a.name, sources: [{{paper_id: p.id, title: p.title, url: p.source_url}}]}} AS value,
      [p.id] AS paper_ids, {_HOP_FACT_TAIL}
    ORDER BY object_id, subject_id LIMIT $limit
    """,
)
