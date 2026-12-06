"""Generate candidate questions from existing graph entities.

Two modes:

* Legacy (``per_action == 0``): the canonical query templates over a single fixed set
  of entities. Kept for deterministic fake-provider plumbing tests.
* Sampling (``per_action > 0``): draws up to ``per_action`` entities per query template from
  the live catalog so the training set is large and diverse.

Every case carries the runtime-aligned gold fields (``entity_mentions``, ``filters``,
``verified_facts``) so review and evaluation can reproduce the graph facts the chatbot
uses at inference time. Cases are candidates only and stay ``needs_review`` until reviewed.

Package layout (pure code motion from the original single module):

- ``templates``: QUESTION_TEMPLATES, QUESTION_VARIANTS, DEFAULT_FILTERS
- ``specs``: Spec plus the legacy and sampled spec builders
- ``generator``: generate() and build_repository()
- ``__main__``: the CLI entry point
"""

from __future__ import annotations

from datasets.generate_from_graph.generator import build_repository, generate
from datasets.generate_from_graph.specs import (
    Spec,
    _legacy_specs,
    _sampled_specs,
    _unique_name_entities,
)
from datasets.generate_from_graph.templates import (
    DEFAULT_FILTERS,
    QUESTION_TEMPLATES,
    QUESTION_VARIANTS,
)

__all__ = [
    "DEFAULT_FILTERS",
    "QUESTION_TEMPLATES",
    "QUESTION_VARIANTS",
    "Spec",
    "_legacy_specs",
    "_sampled_specs",
    "_unique_name_entities",
    "build_repository",
    "generate",
]
