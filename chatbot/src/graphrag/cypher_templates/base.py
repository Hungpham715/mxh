"""Shared building blocks for the Cypher template package."""

from __future__ import annotations

import re
from dataclasses import dataclass

from graphrag.models import QueryAction


@dataclass(frozen=True)
class CypherTemplate:
    action: QueryAction | str
    cypher: str
    required_params: frozenset[str]


# `CALL db.index.*` is blocked except the two read-only search procedures used by hybrid
# retrieval (vector and full-text queryNodes). Index creation/drop stays forbidden.
WRITE_KEYWORDS = re.compile(
    r"\b(CREATE|MERGE|SET|DELETE|DETACH|DROP|REMOVE|FOREACH|LOAD\s+CSV"
    r"|CALL\s+db\.index\.(?!vector\.queryNodes\b|fulltext\.queryNodes\b))",
    re.IGNORECASE,
)


def _template(action: QueryAction, cypher: str, *required: str) -> CypherTemplate:
    normalized = "\n".join(line.rstrip() for line in cypher.strip().splitlines())
    if WRITE_KEYWORDS.search(normalized):
        raise ValueError(f"write operation is forbidden in template {action}")
    return CypherTemplate(action=action, cypher=normalized, required_params=frozenset(required))


def _read_only_template(name: str, cypher: str, *required: str) -> CypherTemplate:
    normalized = "\n".join(line.rstrip() for line in cypher.strip().splitlines())
    if WRITE_KEYWORDS.search(normalized):
        raise ValueError(f"write operation is forbidden in search template {name}")
    return CypherTemplate(action=name, cypher=normalized, required_params=frozenset(required))
