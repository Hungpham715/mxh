"""The QueryAction catalog: TEMPLATES plus its lookup helper."""

from __future__ import annotations

from graphrag.cypher_templates.base import CypherTemplate
from graphrag.cypher_templates.catalog_authors_papers import AUTHOR_PAPER_TEMPLATES
from graphrag.cypher_templates.catalog_enrichment import ENRICHMENT_TEMPLATES
from graphrag.models import QueryAction

TEMPLATES: dict[QueryAction, CypherTemplate] = {
    **AUTHOR_PAPER_TEMPLATES,
    **ENRICHMENT_TEMPLATES,
}


def get_template(action: QueryAction) -> CypherTemplate:
    return TEMPLATES[action]
