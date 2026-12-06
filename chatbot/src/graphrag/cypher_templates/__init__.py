"""Developer-owned, parameterized, read-only Cypher catalog.

Facade module: re-exports the public names of the child modules so that
`from graphrag.cypher_templates import X` keeps working unchanged.
"""

from graphrag.cypher_templates.base import WRITE_KEYWORDS, CypherTemplate
from graphrag.cypher_templates.concept_templates import (
    CONCEPT_TEMPLATES,
    PAPER_CONCEPT_EDGES_PER_PAPER,
)
from graphrag.cypher_templates.global_templates import GLOBAL_TEMPLATES
from graphrag.cypher_templates.hop_templates import HOP_TEMPLATES
from graphrag.cypher_templates.hybrid_search import (
    FULLTEXT_INDEX_NAME,
    HYBRID_TEMPLATES,
    SEARCH_TEMPLATES,
    VECTOR_INDEX_NAME,
)
from graphrag.cypher_templates.query_catalog import TEMPLATES, get_template

__all__ = [
    "CONCEPT_TEMPLATES",
    "CypherTemplate",
    "FULLTEXT_INDEX_NAME",
    "GLOBAL_TEMPLATES",
    "HOP_TEMPLATES",
    "HYBRID_TEMPLATES",
    "PAPER_CONCEPT_EDGES_PER_PAPER",
    "SEARCH_TEMPLATES",
    "TEMPLATES",
    "VECTOR_INDEX_NAME",
    "WRITE_KEYWORDS",
    "get_template",
]
