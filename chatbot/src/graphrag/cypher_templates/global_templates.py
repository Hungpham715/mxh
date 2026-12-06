"""Global (corpus-level) question templates read by `graphrag.corpus_overview`."""

from __future__ import annotations

from graphrag.cypher_templates.base import CypherTemplate, _read_only_template

# --- Global (corpus-level) questions ------------------------------------------------------
# Code-owned, like the hop templates: `graphrag.corpus_overview` reads every paper once with
# its labels and author ids, then summarises the corpus in Python. Pattern comprehensions keep
# one row per paper (several OPTIONAL MATCH + collect would multiply rows). Every node and edge
# is filtered by its scope; $limit is a hard cap (the caller fetches limit + 1 to detect it).
GLOBAL_TEMPLATES: dict[str, CypherTemplate] = {}
GLOBAL_TEMPLATES["corpus_papers"] = _read_only_template(
    "corpus_papers",
    """
    MATCH (p:Paper) WHERE p.scope_id = $scope
    RETURN p.id AS paper_id, p.title AS title, p.year AS year, p.source_url AS url,
      [(a:Author)-[r:FIRST_AUTHOR_OF|OTHER_AUTHOR_OF]->(p)
        WHERE a.scope_id = $scope AND r.scope_id = $scope | a.id] AS author_ids,
      [(p)-[r:HAS_TOPIC]->(t:Topic)
        WHERE r.scope_id = $scope AND t.scope_id = $scope | t.name] AS topics,
      [(p)-[r:ADDRESSES_TASK]->(n:Task)
        WHERE r.scope_id = $enrichment_scope AND n.scope_id = $enrichment_scope | n.name] AS tasks,
      [(p)-[r:USES_METHOD]->(n:Method)
        WHERE r.scope_id = $enrichment_scope AND n.scope_id = $enrichment_scope | n.name] AS methods
    ORDER BY paper_id LIMIT $limit
    """,
)
