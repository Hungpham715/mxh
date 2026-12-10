"""Multi-hop questions: plan a short path over the graph schema and walk it step by step.

Why this module exists
----------------------
The intent parser maps a question to ONE catalog action, and every catalog action is one graph
step. A question such as "Tác giả của những bài dùng phương pháp Adapter thuộc cơ quan nào?"
needs several steps (Method -> Paper -> Author -> Institution). The LLM next-step loop could in
theory chain actions, but the 0.6B model stops after the first step, and each catalog action
takes a single id. Such questions were answered with first-step facts only.

What it does
------------
1. `detect_multi_hop` (pure code, no LLM): find the anchors (exact catalog names in the
   question), the asked-for node type ("cơ quan nào", "bộ dữ liệu nào", ...) and the other type
   words the question mentions. Then pick the shortest schema path that passes through them.
2. `walk_path`: run one reviewed read-only hop template per step over the whole frontier.
3. `compose_outcome`: build a deterministic answer that shows the path taken and, for every
   result, one evidence trail back to the anchor. Only edges on those trails become facts.

Pattern classification: deterministic, code-owned routing over trusted catalog names is a
project convention here (see `reconcile_catalog_relation_cues` and concept linking). Planning a
path with breadth-first search over a schema graph is a standard technique; the keyword lists
below are a custom choice for this corpus.
"""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from graphrag.entity_linking import normalize_name
from graphrag.evidence import EvidenceNormalizer
from graphrag.graph.base import EntityRecord, GraphRepository
from graphrag.models import EntityMention, GraphFact, LinkedEntity
from graphrag.multi_hop.compose_answers import (
    _compose_chain,
    _compose_intersection,
    _compose_shared_answer,
    _facts_for_shown,
    compose_outcome,
)
from graphrag.multi_hop.compose_helpers import (
    _fact_name,
    _level_counts,
    _names_by_id,
    _node_noun,
    _numbered,
    _one_id_per_name,
    _prune_levels,
    _prune_to_results,
    _sorted_by_name,
    _status,
    _trail_ids,
)
from graphrag.multi_hop.detection import (
    _anchor_type_conflict,
    _appears_as_whole_words,
    _blank_anchor_names,
    _chain_plan,
    _drop_common_word_anchors,
    _intersection_plan,
    _mentions_unsupported_relation,
    _use_first_author,
    detect_multi_hop,
)
from graphrag.multi_hop.execution import (
    _paper_filter,
    _unique_object_ids,
    catalog_id_mentions,
    run_plan,
    shared_ids,
    shortest_path,
    walk_path,
)
from graphrag.multi_hop.plan import (
    HopLevel,
    MultiHopOutcome,
    MultiHopPlan,
    Walk,
    asked_kinds,
    find_type_words,
)

# Rows fetched per step. Hop rows are internal working data (one row per edge), so this is far
# larger than the page of displayed answers: totals ("Có N cơ quan") must be exact even when
# only the first page is listed. The whole graph has ~6,100 authorship and ~4,300 affiliation
from graphrag.multi_hop.schema import (
    FIRST_AUTHOR_EDGE,
    HOP_EDGES,
    HOP_ROW_LIMIT,
    MAX_INTERSECTION_PATH_STEPS,
    MAX_TAIL_STEPS,
    MIN_ID_LENGTH,
    NATIVE_CHAINS,
    UNSUPPORTED_RELATION_WORDS,
    HopEdge,
)
from graphrag.multi_hop.vocabulary import (
    ANCHOR_PLACEHOLDER,
    ASKED_BEFORE,
    CORPUS_PHRASE,
    DETOUR_KINDS,
    FIRST_AUTHOR_PATTERN,
    INSTITUTION_WHERE_PATTERN,
    LABEL_NOUNS,
    TEXT_MINED_KINDS,
    TEXT_MINED_LABELS,
    TYPE_WORDS,
    VENUE_WHERE_LATER_PATTERN,
    VENUE_WHERE_PATTERN,
    VI_ASKED_AFTER,
    WHO_PATTERN,
)

__all__ = [
    '_anchor_type_conflict',
    '_appears_as_whole_words',
    '_blank_anchor_names',
    '_chain_plan',
    '_compose_chain',
    '_compose_intersection',
    '_compose_shared_answer',
    '_drop_common_word_anchors',
    '_fact_name',
    '_facts_for_shown',
    '_intersection_plan',
    '_level_counts',
    '_mentions_unsupported_relation',
    '_names_by_id',
    '_node_noun',
    '_numbered',
    '_one_id_per_name',
    '_paper_filter',
    '_prune_levels',
    '_prune_to_results',
    '_sorted_by_name',
    '_status',
    '_trail_ids',
    '_unique_object_ids',
    '_use_first_author',
    'ANCHOR_PLACEHOLDER',
    'ASKED_BEFORE',
    'CORPUS_PHRASE',
    'DETOUR_KINDS',
    'EntityMention',
    'EntityRecord',
    'EvidenceNormalizer',
    'FIRST_AUTHOR_EDGE',
    'FIRST_AUTHOR_PATTERN',
    'GraphFact',
    'GraphRepository',
    'HOP_EDGES',
    'HOP_ROW_LIMIT',
    'HopEdge',
    'HopLevel',
    'INSTITUTION_WHERE_PATTERN',
    'LABEL_NOUNS',
    'LinkedEntity',
    'Literal',
    'MAX_INTERSECTION_PATH_STEPS',
    'MAX_TAIL_STEPS',
    'MIN_ID_LENGTH',
    'MultiHopOutcome',
    'MultiHopPlan',
    'NATIVE_CHAINS',
    'TEXT_MINED_KINDS',
    'TEXT_MINED_LABELS',
    'TYPE_WORDS',
    'UNSUPPORTED_RELATION_WORDS',
    'VENUE_WHERE_PATTERN',
    'VENUE_WHERE_LATER_PATTERN',
    'VI_ASKED_AFTER',
    'WHO_PATTERN',
    'Walk',
    'annotations',
    'asked_kinds',
    'catalog_id_mentions',
    'compose_outcome',
    'dataclass',
    'deque',
    'detect_multi_hop',
    'field',
    'find_type_words',
    'normalize_name',
    're',
    'run_plan',
    'shared_ids',
    'shortest_path',
    'time',
    'walk_path',
]
