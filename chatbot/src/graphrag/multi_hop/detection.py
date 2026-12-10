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

from graphrag.entity_linking import normalize_name
from graphrag.models import EntityMention

# Rows fetched per step. Hop rows are internal working data (one row per edge), so this is far
# larger than the page of displayed answers: totals ("Có N cơ quan") must be exact even when
# only the first page is listed. The whole graph has ~6,100 authorship and ~4,300 affiliation
from graphrag.multi_hop.execution import shortest_path
from graphrag.multi_hop.plan import MultiHopPlan, asked_kinds, find_type_words
from graphrag.multi_hop.schema import (
    FIRST_AUTHOR_EDGE,
    MAX_INTERSECTION_PATH_STEPS,
    MAX_TAIL_STEPS,
    NATIVE_CHAINS,
    UNSUPPORTED_RELATION_WORDS,
    HopEdge,
)
from graphrag.multi_hop.vocabulary import (
    ANCHOR_PLACEHOLDER,
    CORPUS_PHRASE,
    DETOUR_KINDS,
    FIRST_AUTHOR_PATTERN,
    TEXT_MINED_KINDS,
)


def _blank_anchor_names(question_norm: str, anchors: list[EntityMention]) -> str:
    """Replace anchor names with a placeholder so title words are not read as type words.

    A placeholder (not blank space) keeps "công trình <title> là gì" from collapsing into
    "công trình là gì", which would look like a question asking for a paper.
    """
    text = question_norm
    for index, anchor in enumerate(anchors):
        text = text.replace(normalize_name(anchor.text), f"{ANCHOR_PLACEHOLDER}{index}")
    return text


def _anchor_type_conflict(
    text: str, type_words: list[tuple[int, int, str]], anchors: list[EntityMention]
) -> bool:
    """True when a type word right before an anchor names a different type.

    "Bài <Siamese ... Relation Extraction> ..." where only "Relation Extraction" matched the
    catalog (as a Method) means the anchor is part of a longer, unmatched paper title.
    """
    for index, anchor in enumerate(anchors):
        position = text.find(f"{ANCHOR_PLACEHOLDER}{index}")
        if position < 0:
            continue
        for _, end, kind in type_words:
            if end > position:
                continue
            only_space_between = text[end:position].strip() == ""
            if not only_space_between:
                continue
            word_label = "Author" if kind == "Coauthor" else kind
            if word_label != anchor.type:
                return True
    return False


def _appears_as_whole_words(name: str, question_norm: str) -> bool:
    """Catalog matching is by substring; an anchor must also start and end on word edges.

    Observed: the author "Le Xu" matched inside "examp|le xu|ất hiện".
    """
    pattern = rf"(?<!\w){re.escape(normalize_name(name))}(?!\w)"
    return re.search(pattern, question_norm) is not None


def _drop_common_word_anchors(anchors: list[EntityMention], question: str) -> list[EntityMention]:
    """Ignore a one-word Method/Dataset/Task/Topic name written in a different case.

    The text-mined enrichment layer holds nodes named after ordinary words (observed: a Task
    called "Evaluate"), so "what benchmarks did X evaluate on" gained a second, false anchor.
    Only applied when the question names another entity, so a lone "glue" still links.
    """
    if len(anchors) < 2:
        return anchors
    kept: list[EntityMention] = []
    for anchor in anchors:
        is_one_word = len(anchor.text.split()) == 1
        written_as_in_catalog = re.search(rf"(?<!\w){re.escape(anchor.text)}(?!\w)", question) is not None
        if anchor.type in TEXT_MINED_KINDS and is_one_word and not written_as_in_catalog:
            continue
        kept.append(anchor)
    return kept


def _mentions_unsupported_relation(text: str) -> bool:
    """Whole-word check, so a title word such as "Paths" does not count as "path"."""
    matches = (
        re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text) for word in UNSUPPORTED_RELATION_WORDS
    )
    return any(matches)


def detect_multi_hop(
    question: str, catalog_mentions: list[EntityMention], max_steps: int
) -> MultiHopPlan | None:
    """Return a plan when the question needs more than one graph step, else None.

    None means "not a multi-hop question this module supports"; the caller then keeps the
    normal single-action flow, so a missed detection is never worse than before.
    """
    question_norm = normalize_name(question)
    anchors = [
        mention
        for mention in catalog_mentions
        if mention.type != "Unknown" and _appears_as_whole_words(mention.text, question_norm)
    ]
    anchors = _drop_common_word_anchors(anchors, question)
    if not anchors:
        return None
    text = _blank_anchor_names(question_norm, anchors)
    if _mentions_unsupported_relation(text):
        return None
    text = CORPUS_PHRASE.sub(" ", text)

    type_words = find_type_words(text)
    if _anchor_type_conflict(text, type_words, anchors):
        return None
    asked = asked_kinds(text, type_words)
    # "A dùng M trong bài nào, và bài đó đánh giá trên dataset nào?": answer the dataset part;
    # every listed result names its paper in the evidence trail, which answers "bài nào".
    if len(asked) == 2 and "Paper" in asked:
        asked = asked - {"Paper"}
    if len(asked) != 1:
        return None
    target_kind = next(iter(asked))
    target_label = "Author" if target_kind == "Coauthor" else target_kind

    anchor_labels = {anchor.type for anchor in anchors}
    mentioned = {kind for _, _, kind in type_words}
    required = mentioned - {target_kind} - anchor_labels

    if len(anchors) == 1:
        plan = _chain_plan(anchors[0], target_kind, target_label, required, max_steps)
    else:
        plan = _intersection_plan(anchors, target_kind, target_label, mentioned, max_steps)
    if plan is not None and FIRST_AUTHOR_PATTERN.search(text):
        plan = _use_first_author(plan)
    return plan


def _use_first_author(plan: MultiHopPlan) -> MultiHopPlan:
    """Swap the first Paper -> Author step of a chain for the first-author-only step.

    "Tác giả đầu tiên của bài X thuộc cơ quan nào?" must follow FIRST_AUTHOR_OF, not every author.
    Intersections are left unchanged: no question type asks for that combination.
    """
    if plan.mode != "chain":
        return plan
    path = list(plan.paths[0])
    for index, edge in enumerate(path):
        if edge.name == "paper_to_author":
            path[index] = FIRST_AUTHOR_EDGE
            return MultiHopPlan(
                mode=plan.mode,
                anchors=plan.anchors,
                target_kind=plan.target_kind,
                paths=(tuple(path),),
            )
    return plan


def _chain_plan(
    anchor: EntityMention, target_kind: str, target_label: str, required: set[str], max_steps: int
) -> MultiHopPlan | None:
    detour_required = required & DETOUR_KINDS
    # One graph step is enough: the existing catalog intents answer this question.
    if shortest_path(anchor.type, target_kind, detour_required, max_steps=1) is not None:
        return None

    if anchor.type == target_label:
        # "Other papers by the authors of paper X": the middle type is the whole point, so
        # here every mentioned type counts. With none, it is a citation-style question that
        # has no hop template.
        path_required = required
        if not path_required:
            return None
    else:
        path_required = detour_required

    path = shortest_path(anchor.type, target_kind, path_required, max_steps)
    if path is None or len(path) < 2:
        return None
    if tuple(edge.name for edge in path) in NATIVE_CHAINS:
        return None
    return MultiHopPlan(mode="chain", anchors=(anchor,), target_kind=target_kind, paths=(path,))


def _intersection_plan(
    anchors: list[EntityMention],
    target_kind: str,
    target_label: str,
    mentioned: set[str],
    max_steps: int,
) -> MultiHopPlan | None:
    """Several anchors: the answer is built from what they all share.

    Two shapes:
    - share the target itself: "A1 và A2 cùng thuộc cơ quan nào?", "bài nào của A dùng M?";
    - share a paper, then continue: "bài của A dùng M được đánh giá trên dataset nào?". When
      the question names papers ("bài") or combines anchors of different types, every
      condition applies to the SAME paper and the walk continues from those papers.
    Each anchor may be up to two steps from the shared type; all steps must fit the budget.
    """
    anchor_labels = {anchor.type for anchor in anchors}
    # Conditions of different types ("ở cơ quan I", "về bài toán K") describe the same work;
    # same-type anchors ("A1 và A2 cùng thuộc cơ quan nào") ask what those entities share.
    joins_on_paper = (
        target_label != "Paper"
        and "Paper" not in anchor_labels
        and ("Paper" in mentioned or len(anchor_labels) > 1)
    )

    tail: tuple[HopEdge, ...] = ()
    if joins_on_paper:
        join_kind = "Paper"
        # "đồng tác giả nào" on the shared papers means their authors.
        tail_target = "Author" if target_kind == "Coauthor" else target_kind
        tail_detours = (mentioned & DETOUR_KINDS) - {target_kind, "Coauthor"} - anchor_labels
        tail_path = shortest_path("Paper", tail_target, tail_detours, MAX_TAIL_STEPS)
        if tail_path is None:
            return None
        tail = tail_path
    else:
        join_kind = target_kind
        if target_kind == "Coauthor":
            return None
        if target_label in anchor_labels:
            return None
        # Two authors -> their papers is the dedicated `shared_papers` template.
        if target_label == "Paper" and anchor_labels == {"Author"}:
            return None

    paths: list[tuple[HopEdge, ...]] = []
    for anchor in anchors:
        path = shortest_path(anchor.type, join_kind, set(), MAX_INTERSECTION_PATH_STEPS)
        if path is None:
            return None
        paths.append(path)
    total_steps = sum(len(path) for path in paths) + len(tail)
    if total_steps > max_steps:
        return None
    return MultiHopPlan(
        mode="intersection",
        anchors=tuple(anchors),
        target_kind=target_kind,
        paths=tuple(paths),
        join_kind=join_kind,
        tail=tail,
    )
