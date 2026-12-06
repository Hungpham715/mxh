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

from typing import Literal

from graphrag.models import GraphFact

# Rows fetched per step. Hop rows are internal working data (one row per edge), so this is far
# larger than the page of displayed answers: totals ("Có N cơ quan") must be exact even when
# only the first page is listed. The whole graph has ~6,100 authorship and ~4,300 affiliation
from graphrag.multi_hop.execution import _unique_object_ids
from graphrag.multi_hop.plan import MultiHopPlan, Walk
from graphrag.multi_hop.schema import HopEdge
from graphrag.multi_hop.vocabulary import LABEL_NOUNS, TEXT_MINED_LABELS

# --- 3. Answer composition ---------------------------------------------------------------


def _prune_to_results(walk: Walk, result_ids: set[str]) -> list[list[GraphFact]]:
    """Keep only edges that lie on a path from the walk's start to one of `result_ids`."""
    return _prune_levels([level.facts for level in walk.levels], result_ids)


def _prune_levels(levels: list[list[GraphFact]], result_ids: set[str]) -> list[list[GraphFact]]:
    """Walk the levels backwards, keeping only facts that lead to `result_ids`."""
    needed = set(result_ids)
    pruned: list[list[GraphFact]] = []
    for level in reversed(levels):
        kept = [fact for fact in level if fact.object_id in needed]
        pruned.append(kept)
        needed = {fact.subject_id for fact in kept}
    pruned.reverse()
    return pruned


def _fact_name(fact: GraphFact) -> str:
    if isinstance(fact.value, dict) and fact.value.get("name"):
        return str(fact.value["name"])
    return fact.object_id or fact.subject_id


def _names_by_id(walks: list[Walk]) -> dict[str, str]:
    """Display name of every node the walks reached (and of the anchors)."""
    names: dict[str, str] = {}
    for walk in walks:
        if walk.anchor is not None:
            names[walk.anchor.id] = walk.anchor.name
        for level in walk.levels:
            for fact in level.facts:
                if fact.object_id and fact.object_id not in names:
                    names[fact.object_id] = _fact_name(fact)
    return names


def _trail_ids(kept_levels: list[list[GraphFact]], result_id: str) -> list[str]:
    """One path of node ids from the walk's start up to (not including) the result."""
    trail: list[str] = []
    current_id = result_id
    for level in reversed(kept_levels):
        parent_fact = next((fact for fact in level if fact.object_id == current_id), None)
        if parent_fact is None:
            break
        trail.append(parent_fact.subject_id)
        current_id = parent_fact.subject_id
    trail.reverse()
    return trail


def _node_noun(edge: HopEdge) -> str:
    return LABEL_NOUNS[edge.covers]


def _level_counts(walk: Walk, names: dict[str, str]) -> list[str]:
    """"<count> <noun>" per step, counted by display name like the final answer."""
    counts: list[str] = []
    for level in walk.levels:
        reached = _one_id_per_name(_unique_object_ids(level.facts), names)
        counts.append(f"{len(reached)} {_node_noun(level.edge)}")
    return counts


def _plan_edges(plan: MultiHopPlan) -> list[HopEdge]:
    edges = [edge for path in plan.paths for edge in path]
    edges.extend(plan.tail)
    return edges


def _notes(plan: MultiHopPlan, truncated: bool) -> str:
    notes: list[str] = []
    labels: set[str] = set()
    for edge in _plan_edges(plan):
        labels.add(edge.from_label)
        labels.add(edge.to_label)
    if labels & TEXT_MINED_LABELS:
        notes.append(
            "Quan hệ phương pháp / bộ dữ liệu / bài toán được trích tự động từ abstract, "
            "nên có thể thiếu."
        )
    if truncated:
        notes.append("Có bước trả về quá nhiều dòng nên đã bị cắt; kết quả có thể chưa đầy đủ.")
    if not notes:
        return ""
    return "\n\nLưu ý: " + " ".join(notes)


def _one_id_per_name(node_ids: set[str] | list[str], names: dict[str, str]) -> list[str]:
    """Results are listed and counted by display name.

    The graph holds a few separate nodes with the same name (for example two "York University"
    institutions). Listing the same name twice reads as an error, and the question asks for
    names, so the first node id (in id order) stands for each name.
    """
    chosen: dict[str, str] = {}
    for node_id in sorted(node_ids):
        name_key = names.get(node_id, node_id).casefold()
        if name_key not in chosen:
            chosen[name_key] = node_id
    return list(chosen.values())


def _sorted_by_name(node_ids: set[str] | list[str], names: dict[str, str]) -> list[str]:
    return sorted(node_ids, key=lambda node_id: (names.get(node_id, node_id).casefold(), node_id))


def _numbered(lines: list[str], total: int) -> str:
    body = "\n".join(f"{index}. {line}" for index, line in enumerate(lines, start=1))
    hidden = total - len(lines)
    if hidden > 0:
        body += f"\n(... và {hidden} kết quả khác — danh sách chỉ hiện {len(lines)}/{total} theo thứ tự tên)"
    return body


def _status(truncated: bool, total: int, max_listed: int) -> Literal["answered", "partial"]:
    if truncated or total > max_listed:
        return "partial"
    return "answered"
