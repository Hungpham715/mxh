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

from graphrag.models import GraphFact

# Rows fetched per step. Hop rows are internal working data (one row per edge), so this is far
# larger than the page of displayed answers: totals ("Có N cơ quan") must be exact even when
# only the first page is listed. The whole graph has ~6,100 authorship and ~4,300 affiliation
from graphrag.multi_hop.compose_helpers import (
    _level_counts,
    _names_by_id,
    _node_noun,
    _notes,
    _numbered,
    _one_id_per_name,
    _prune_levels,
    _prune_to_results,
    _sorted_by_name,
    _status,
    _trail_ids,
)
from graphrag.multi_hop.execution import shared_ids
from graphrag.multi_hop.plan import MultiHopOutcome, MultiHopPlan, Walk
from graphrag.multi_hop.vocabulary import LABEL_NOUNS


def compose_outcome(plan: MultiHopPlan, walks: list[Walk], max_listed: int = 100) -> MultiHopOutcome:
    """Answer text, values, and the facts on the evidence trails.

    `max_listed` caps the listed values (the request page size). The total is always stated;
    a longer answer is `partial`, like any other truncated graph answer.
    """
    if plan.mode == "chain":
        return _compose_chain(plan, walks[0], max_listed)
    return _compose_intersection(plan, walks, max_listed)


def _compose_chain(plan: MultiHopPlan, walk: Walk, max_listed: int) -> MultiHopOutcome:
    assert walk.anchor is not None
    names = _names_by_id([walk])
    anchor_text = f"{LABEL_NOUNS[walk.anchor.label]} «{walk.anchor.name}»"
    path_text = " → ".join([anchor_text, *_level_counts(walk, names)])
    hop_truncated = any(level.truncated for level in walk.levels)

    if not walk.completed:
        broken_index = len(walk.levels)
        broken_edge = walk.path[broken_index - 1]
        answer = (
            f"Em đã đi theo chuỗi quan hệ trong graph: {path_text}.\n"
            f"Chuỗi bị đứt ở bước {broken_index} "
            f"({LABEL_NOUNS[broken_edge.from_label]} → {_node_noun(broken_edge)}): "
            "graph không có kết nối nào ở bước này, nên em không có kết quả để trả lời."
            + _notes(plan, hop_truncated)
        )
        return MultiHopOutcome("not_found", "multi_hop_broken_chain", answer, [], [], hop_truncated)

    results = _one_id_per_name(walk.final_ids, names)
    kept_levels = _prune_to_results(walk, set(results))
    shown_ids = _sorted_by_name(results, names)[:max_listed]

    lines: list[str] = []
    for node_id in shown_ids:
        # The anchor starts every trail; show only the nodes in between.
        trail = [names.get(trail_id, trail_id) for trail_id in _trail_ids(kept_levels, node_id)[1:]]
        line = names[node_id]
        if trail:
            line += " — qua: " + " → ".join(trail)
        lines.append(line)

    target_noun = LABEL_NOUNS[plan.target_kind]
    answer = (
        f"Em đã đi theo chuỗi quan hệ trong graph: {path_text}.\n\n"
        f"Có {len(results)} {target_noun}:\n{_numbered(lines, len(results))}"
        + _notes(plan, hop_truncated)
    )
    facts = _facts_for_shown(kept_levels, set(shown_ids))
    status = _status(hop_truncated, len(results), max_listed)
    values = [names[node_id] for node_id in shown_ids]
    return MultiHopOutcome(status, "multi_hop_chain", answer, values, facts, status == "partial")


def _facts_for_shown(kept_levels: list[list[GraphFact]], shown_ids: set[str]) -> list[GraphFact]:
    """Evidence facts for the listed results only (citations stay proportional to the answer)."""
    return [fact for level in _prune_levels(kept_levels, shown_ids) for fact in level]


def _compose_intersection(plan: MultiHopPlan, walks: list[Walk], max_listed: int) -> MultiHopOutcome:
    anchor_walks = walks[: len(plan.anchors)]
    tail_walk = walks[len(plan.anchors)] if len(walks) > len(plan.anchors) else None
    hop_truncated = any(level.truncated for walk in walks for level in walk.levels)
    names = _names_by_id(walks)

    join_noun = LABEL_NOUNS[plan.join_kind]
    sides: list[str] = []
    for walk in anchor_walks:
        assert walk.anchor is not None
        sides.append(
            f"các {join_noun} nối với {LABEL_NOUNS[walk.anchor.label]} «{walk.anchor.name}» "
            f"({len(set(walk.final_ids))})"
        )
    sides_text = " và ".join(sides)
    join_ids = shared_ids(anchor_walks)

    if not join_ids:
        answer = (
            f"Em đã lấy phần chung của {sides_text}, nhưng không có {join_noun} nào "
            "thoả tất cả điều kiện." + _notes(plan, hop_truncated)
        )
        return MultiHopOutcome("not_found", "multi_hop_empty_intersection", answer, [], [], hop_truncated)

    if not plan.tail:
        return _compose_shared_answer(
            plan, anchor_walks, join_ids, names, sides_text, hop_truncated, max_listed
        )

    assert tail_walk is not None
    tail_text = " → ".join([f"{len(join_ids)} {join_noun}", *_level_counts(tail_walk, names)])
    target_noun = LABEL_NOUNS[plan.target_kind]
    if not tail_walk.completed:
        answer = (
            f"Em đã lấy phần chung của {sides_text}: có {len(join_ids)} {join_noun} thoả tất cả "
            f"điều kiện. Đi tiếp ({tail_text}) thì graph không có {target_noun} nào nối với chúng."
            + _notes(plan, hop_truncated)
        )
        return MultiHopOutcome("not_found", "multi_hop_broken_chain", answer, [], [], hop_truncated)

    results = _one_id_per_name(tail_walk.final_ids, names)
    kept_tail = _prune_to_results(tail_walk, set(results))
    shown_ids = _sorted_by_name(results, names)[:max_listed]
    lines: list[str] = []
    for node_id in shown_ids:
        # Tail trails start at the shared node (the paper that satisfies every condition).
        trail = [names.get(trail_id, trail_id) for trail_id in _trail_ids(kept_tail, node_id)]
        line = names[node_id]
        if trail:
            line += " — qua: " + " → ".join(trail)
        lines.append(line)

    tail_facts = _prune_levels(kept_tail, set(shown_ids))
    used_join_ids = {fact.subject_id for fact in tail_facts[0]} if tail_facts else set()
    facts = [fact for level in tail_facts for fact in level]
    for walk in anchor_walks:
        for level in _prune_to_results(walk, used_join_ids):
            facts.extend(level)

    answer = (
        f"Em đã lấy phần chung của {sides_text}: có {len(join_ids)} {join_noun} thoả tất cả "
        f"điều kiện, rồi đi tiếp {tail_text}.\n\n"
        f"Có {len(results)} {target_noun}:\n{_numbered(lines, len(results))}"
        + _notes(plan, hop_truncated)
    )
    status = _status(hop_truncated, len(results), max_listed)
    values = [names[node_id] for node_id in shown_ids]
    return MultiHopOutcome(status, "multi_hop_intersection_chain", answer, values, facts, status == "partial")


def _compose_shared_answer(
    plan: MultiHopPlan,
    anchor_walks: list[Walk],
    join_ids: set[str],
    names: dict[str, str],
    sides_text: str,
    hop_truncated: bool,
    max_listed: int,
) -> MultiHopOutcome:
    """The shared nodes are the answer ("bài nào vừa dùng M vừa đánh giá trên D")."""
    target_noun = LABEL_NOUNS[plan.target_kind]
    join_ids = set(_one_id_per_name(join_ids, names))
    shown_ids = _sorted_by_name(join_ids, names)[:max_listed]
    facts: list[GraphFact] = []
    for walk in anchor_walks:
        for level in _prune_to_results(walk, set(shown_ids)):
            facts.extend(level)
    lines = [names[node_id] for node_id in shown_ids]
    answer = (
        f"Em đã lấy phần chung của {sides_text}.\n\n"
        f"Có {len(join_ids)} {target_noun} thoả tất cả điều kiện:\n"
        f"{_numbered(lines, len(join_ids))}" + _notes(plan, hop_truncated)
    )
    status = _status(hop_truncated, len(join_ids), max_listed)
    return MultiHopOutcome(status, "multi_hop_intersection", answer, lines, facts, status == "partial")
