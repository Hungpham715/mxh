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
from dataclasses import dataclass, field
from typing import Literal

from graphrag.models import EntityMention, GraphFact, LinkedEntity

# Rows fetched per step. Hop rows are internal working data (one row per edge), so this is far
# larger than the page of displayed answers: totals ("Có N cơ quan") must be exact even when
# only the first page is listed. The whole graph has ~6,100 authorship and ~4,300 affiliation
from graphrag.multi_hop.schema import HopEdge
from graphrag.multi_hop.vocabulary import (
    ASKED_BEFORE,
    INSTITUTION_WHERE_PATTERN,
    TYPE_WORDS,
    VENUE_WHERE_LATER_PATTERN,
    VENUE_WHERE_PATTERN,
    VI_ASKED_AFTER,
    WHO_PATTERN,
)


@dataclass(frozen=True)
class MultiHopPlan:
    """What to run.

    chain: one anchor; `paths[0]` leads from it to the target.
    intersection: `paths[i]` leads from `anchors[i]` to `join_kind`; the shared nodes are the
    ones every anchor reaches. Without `tail` they are the answer ("papers by A that use M").
    With `tail` the walk continues from them to the target ("... evaluated on which datasets?").
    """

    mode: Literal["chain", "intersection"]
    anchors: tuple[EntityMention, ...]
    target_kind: str
    paths: tuple[tuple[HopEdge, ...], ...]
    join_kind: str = ""
    tail: tuple[HopEdge, ...] = ()


@dataclass
class HopLevel:
    """Facts produced by one executed step (target node = fact.object_id)."""

    edge: HopEdge
    facts: list[GraphFact]
    truncated: bool
    duration_ms: int


@dataclass
class Walk:
    """One path walked from a set of start nodes: an anchor, or the shared nodes of a join."""

    start_label: str
    start_ids: list[str]
    path: tuple[HopEdge, ...]
    anchor: LinkedEntity | None = None
    levels: list[HopLevel] = field(default_factory=list)
    final_ids: list[str] = field(default_factory=list)

    @property
    def completed(self) -> bool:
        return len(self.levels) == len(self.path) and bool(self.final_ids)


@dataclass
class MultiHopOutcome:
    status: Literal["answered", "partial", "not_found"]
    stop_reason: str
    answer: str
    values: list[str]
    facts: list[GraphFact]
    truncated: bool


# --- 1. Detection and path planning ------------------------------------------------------


def find_type_words(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end, kind) for every type word, longest phrases first, no overlaps."""
    remaining = text
    found: list[tuple[int, int, str]] = []
    phrases = sorted(TYPE_WORDS, key=lambda item: -len(item[0]))
    for phrase, kind in phrases:
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
        for match in pattern.finditer(remaining):
            found.append((match.start(), match.end(), kind))
        # Blank matched spans (same length) so shorter phrases cannot match inside them.
        remaining = pattern.sub(lambda match: " " * len(match.group(0)), remaining)
    found.sort()
    return found


def asked_kinds(text: str, type_words: list[tuple[int, int, str]]) -> set[str]:
    """Kinds the question asks for: a type word next to a question word, or who/where."""
    kinds: set[str] = set()
    for start, end, kind in type_words:
        question_word_after = VI_ASKED_AFTER.match(text[end:]) is not None
        request_word_before = ASKED_BEFORE.search(text[:start]) is not None
        if question_word_after or request_word_before:
            kinds.add(kind)
    if kinds:
        # An explicit "<type> nào" wins over who/where: in "những ai ... thì thuộc viện nào"
        # the "who" describes the people whose institution is asked for.
        return kinds
    if WHO_PATTERN.search(text):
        kinds.add("Author")
    elif VENUE_WHERE_PATTERN.search(text) or VENUE_WHERE_LATER_PATTERN.search(text):
        kinds.add("Venue")
    elif INSTITUTION_WHERE_PATTERN.search(text):
        kinds.add("Institution")
    return kinds
