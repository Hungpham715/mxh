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
3. `compose_outcome`: answer directly from the final results. Only edges on the paths to
   displayed results become evidence facts and stay available through the API.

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
    _names_by_id,
    _numbered,
    _one_id_per_name,
    _prune_levels,
    _prune_to_results,
    _sorted_by_name,
    _status,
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
    hop_truncated = any(level.truncated for level in walk.levels)

    if not walk.completed:
        answer = (
            f"Không tìm thấy {LABEL_NOUNS[plan.target_kind]} nào phù hợp với câu hỏi "
            f"về {walk.anchor.name}."
        )
        return MultiHopOutcome("not_found", "multi_hop_broken_chain", answer, [], [], hop_truncated)

    results = _one_id_per_name(walk.final_ids, names)
    kept_levels = _prune_to_results(walk, set(results))
    shown_ids = _sorted_by_name(results, names)[:max_listed]

    lines = [names[node_id] for node_id in shown_ids]
    answer = _render_results(_chain_intro(plan, walk, len(results), hop_truncated), lines, len(results))
    facts = _facts_for_shown(kept_levels, set(shown_ids))
    status = _status(hop_truncated, len(results), max_listed)
    values = [names[node_id] for node_id in shown_ids]
    return MultiHopOutcome(status, "multi_hop_chain", answer, values, facts, status == "partial")


def _chain_intro(plan: MultiHopPlan, walk: Walk, count: int, truncated: bool) -> str:
    assert walk.anchor is not None
    anchor = walk.anchor.name
    amount = f"ít nhất {count}" if truncated else str(count)
    kinds = [edge.covers for edge in walk.path]
    if walk.anchor.label == "Institution" and plan.target_kind == "Method":
        return f"Trong công bố của các tác giả thuộc {anchor}, có {amount} phương pháp"
    if walk.anchor.label == "Paper" and "Coauthor" in kinds and plan.target_kind == "Institution":
        return f"Cộng sự của các tác giả bài {anchor} được ghi nhận tại {amount} cơ quan"
    if walk.anchor.label == "Topic" and plan.target_kind == "Institution":
        return f"Tác giả viết về chủ đề {anchor} được ghi nhận tại {amount} cơ quan"
    if walk.anchor.label == "Author" and "Coauthor" in kinds and plan.target_kind == "Dataset":
        return f"Cộng sự của {anchor} đã dùng {amount} bộ dữ liệu"
    if walk.anchor.label == "Task" and "Coauthor" in kinds and plan.target_kind == "Institution":
        return f"Đồng tác giả của những người nghiên cứu {anchor} được ghi nhận tại {amount} cơ quan"
    return f"Có {amount} {LABEL_NOUNS[plan.target_kind]} liên quan đến {anchor}"


def _render_results(intro: str, lines: list[str], total: int) -> str:
    if total == 1 and len(lines) == 1:
        return f"{intro}: {lines[0]}."
    return f"{intro}:\n\n{_numbered(lines, total)}"


def _facts_for_shown(kept_levels: list[list[GraphFact]], shown_ids: set[str]) -> list[GraphFact]:
    """Evidence facts for the listed results only (citations stay proportional to the answer)."""
    return [fact for level in _prune_levels(kept_levels, shown_ids) for fact in level]


def _compose_intersection(plan: MultiHopPlan, walks: list[Walk], max_listed: int) -> MultiHopOutcome:
    anchor_walks = walks[: len(plan.anchors)]
    tail_walk = walks[len(plan.anchors)] if len(walks) > len(plan.anchors) else None
    hop_truncated = any(level.truncated for walk in walks for level in walk.levels)
    names = _names_by_id(walks)

    join_noun = LABEL_NOUNS[plan.join_kind]
    join_ids = shared_ids(anchor_walks)

    if not join_ids:
        answer = f"Không tìm thấy {join_noun} nào thỏa đồng thời các điều kiện bạn hỏi."
        return MultiHopOutcome("not_found", "multi_hop_empty_intersection", answer, [], [], hop_truncated)

    if not plan.tail:
        return _compose_shared_answer(
            plan, anchor_walks, join_ids, names, hop_truncated, max_listed
        )

    assert tail_walk is not None
    target_noun = LABEL_NOUNS[plan.target_kind]
    if not tail_walk.completed:
        answer = f"Không tìm thấy {target_noun} nào thỏa đồng thời các điều kiện bạn hỏi."
        return MultiHopOutcome("not_found", "multi_hop_broken_chain", answer, [], [], hop_truncated)

    results = _one_id_per_name(tail_walk.final_ids, names)
    kept_tail = _prune_to_results(tail_walk, set(results))
    shown_ids = _sorted_by_name(results, names)[:max_listed]
    lines = [names[node_id] for node_id in shown_ids]

    tail_facts = _prune_levels(kept_tail, set(shown_ids))
    used_join_ids = {fact.subject_id for fact in tail_facts[0]} if tail_facts else set()
    facts = [fact for level in tail_facts for fact in level]
    for walk in anchor_walks:
        for level in _prune_to_results(walk, used_join_ids):
            facts.extend(level)

    amount = f"ít nhất {len(results)}" if hop_truncated else str(len(results))
    answer = _render_results(
        f"Có {amount} {target_noun} thỏa đồng thời các điều kiện bạn hỏi", lines, len(results)
    )
    status = _status(hop_truncated, len(results), max_listed)
    values = [names[node_id] for node_id in shown_ids]
    return MultiHopOutcome(status, "multi_hop_intersection_chain", answer, values, facts, status == "partial")


def _compose_shared_answer(
    plan: MultiHopPlan,
    anchor_walks: list[Walk],
    join_ids: set[str],
    names: dict[str, str],
    hop_truncated: bool,
    max_listed: int,
) -> MultiHopOutcome:
    """The shared nodes are the answer ("bài nào vừa dùng M vừa đánh giá trên D")."""
    join_ids = set(_one_id_per_name(join_ids, names))
    shown_ids = _sorted_by_name(join_ids, names)[:max_listed]
    facts: list[GraphFact] = []
    for walk in anchor_walks:
        for level in _prune_to_results(walk, set(shown_ids)):
            facts.extend(level)
    lines = [names[node_id] for node_id in shown_ids]
    answer = _render_results(
        _shared_intro(plan, len(join_ids), hop_truncated), lines, len(join_ids)
    )
    status = _status(hop_truncated, len(join_ids), max_listed)
    return MultiHopOutcome(status, "multi_hop_intersection", answer, lines, facts, status == "partial")


def _shared_intro(plan: MultiHopPlan, count: int, truncated: bool) -> str:
    amount = f"ít nhất {count}" if truncated else str(count)
    anchors = {anchor.type: anchor.text for anchor in plan.anchors}
    if plan.target_kind == "Method" and all(anchor.type == "Paper" for anchor in plan.anchors):
        return f"Hai bài này cùng dùng {amount} phương pháp"
    if plan.target_kind == "Institution" and all(anchor.type == "Author" for anchor in plan.anchors):
        return f"Hai tác giả này cùng được ghi nhận tại {amount} cơ quan"
    if plan.target_kind == "Paper" and {"Author", "Method", "Dataset"} <= anchors.keys():
        return (
            f"Có {amount} bài báo của {anchors['Author']} dùng {anchors['Method']} "
            f"và được đánh giá trên {anchors['Dataset']}"
        )
    if plan.target_kind == "Paper" and {"Author", "Method"} <= anchors.keys():
        return f"Có {amount} bài báo của {anchors['Author']} dùng {anchors['Method']}"
    if plan.target_kind == "Paper" and {"Institution", "Method"} <= anchors.keys():
        return (
            f"Có {amount} bài báo của tác giả thuộc {anchors['Institution']} "
            f"dùng {anchors['Method']}"
        )
    return f"Có {amount} {LABEL_NOUNS[plan.target_kind]} thỏa đồng thời các điều kiện bạn hỏi"
