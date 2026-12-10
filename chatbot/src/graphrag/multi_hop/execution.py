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

from graphrag.entity_linking import normalize_name
from graphrag.evidence import EvidenceNormalizer
from graphrag.graph.base import EntityRecord, GraphRepository
from graphrag.models import EntityMention, GraphFact, LinkedEntity

# Rows fetched per step. Hop rows are internal working data (one row per edge), so this is far
# larger than the page of displayed answers: totals ("Có N cơ quan") must be exact even when
# only the first page is listed. The whole graph has ~6,100 authorship and ~4,300 affiliation
from graphrag.multi_hop.plan import HopLevel, MultiHopPlan, Walk
from graphrag.multi_hop.schema import HOP_EDGES, HOP_ROW_LIMIT, MIN_ID_LENGTH, HopEdge


def shortest_path(
    start_label: str, target_kind: str, required: set[str], max_steps: int
) -> tuple[HopEdge, ...] | None:
    """Breadth-first search over the schema for the shortest path covering `required`.

    The path must end on the target label. Asking for "Coauthor" means the target is an
    Author reached through the coauthor step.
    """
    target_label = "Author" if target_kind == "Coauthor" else target_kind
    goal_required = set(required)
    if target_kind == "Coauthor":
        goal_required.add("Coauthor")

    queue: deque[tuple[str, frozenset[str], tuple[HopEdge, ...]]] = deque()
    queue.append((start_label, frozenset(), ()))
    # The start state is NOT marked as seen: a path may end on the start label
    # (Author -> coauthor Author, Paper -> Author -> Paper).
    seen: set[tuple[str, frozenset[str]]] = set()
    while queue:
        label, covered, path = queue.popleft()
        if path and label == target_label and goal_required <= covered:
            return path
        if len(path) >= max_steps:
            continue
        for edge in HOP_EDGES:
            if edge.from_label != label:
                continue
            new_covered = covered
            if edge.covers in goal_required:
                new_covered = covered | {edge.covers}
            state = (edge.to_label, new_covered)
            if state in seen:
                continue
            seen.add(state)
            queue.append((edge.to_label, new_covered, path + (edge,)))
    return None

# --- 2. Execution ------------------------------------------------------------------------


def _unique_object_ids(facts: list[GraphFact]) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for fact in facts:
        if fact.object_id is None or fact.object_id in seen:
            continue
        seen.add(fact.object_id)
        ids.append(fact.object_id)
    return ids


def _paper_filter(
    edge: HopEdge,
    previous_edge: HopEdge | None,
    previous_input_ids: list[str],
    previous_facts: list[GraphFact],
) -> list[str] | None:
    """Papers an affiliation step must stay on, or None for no restriction.

    An affiliation (Author -> Institution) is recorded per paper. Two steps keep it tied to the
    papers the chain actually went through:
    - Paper -> Author -> Institution: only affiliations evidenced on those papers
      ("the authors of paper X belong to ..." means their affiliation ON paper X).
    - Institution -> Author -> Paper: only papers that evidence that affiliation
      ("authors at institution X used ..." means papers written AT X).
    Other steps (for example coauthor -> Institution) are not restricted: a coauthor's
    affiliation is not recorded on the chain's papers.
    """
    if previous_edge is None:
        return None
    follows_paper_authors = previous_edge.name in {"paper_to_author", "paper_to_first_author"}
    if edge.name == "author_to_institution" and follows_paper_authors:
        return sorted(set(previous_input_ids))
    if edge.name == "author_to_paper" and previous_edge.name == "institution_to_author":
        evidence_paper_ids: set[str] = set()
        for fact in previous_facts:
            evidence_paper_ids.update(fact.paper_ids)
        return sorted(evidence_paper_ids)
    return None


async def walk_path(
    repository: GraphRepository,
    start_label: str,
    start_ids: list[str],
    path: tuple[HopEdge, ...],
    exclude_from_results: set[str],
    anchor: LinkedEntity | None = None,
    row_limit: int = HOP_ROW_LIMIT,
) -> Walk:
    """Run the path step by step from `start_ids`; stops early when a step reaches nothing.

    `exclude_from_results` is removed from the LAST step only: an anchor is never its own
    answer ("which OTHER papers..."), but intermediate steps keep it ("methods used by the
    authors of paper X" includes paper X itself).
    """
    normalizer = EvidenceNormalizer()
    walk = Walk(start_label=start_label, start_ids=list(start_ids), path=path, anchor=anchor)
    frontier = sorted(set(start_ids))
    # The step just executed, the ids it started from, and the facts it produced.
    previous_edge: HopEdge | None = None
    previous_input_ids: list[str] = []
    previous_facts: list[GraphFact] = []

    for step_index, edge in enumerate(path):
        is_last_step = step_index == len(path) - 1
        paper_filter = _paper_filter(edge, previous_edge, previous_input_ids, previous_facts)

        started = time.perf_counter()
        result = await repository.execute_hop(edge.name, frontier, paper_filter, row_limit)
        duration_ms = int((time.perf_counter() - started) * 1000)

        facts = normalizer.normalize(result.records)
        if is_last_step and exclude_from_results:
            facts = [fact for fact in facts if fact.object_id not in exclude_from_results]
        walk.levels.append(HopLevel(edge, facts, result.truncated, duration_ms))

        previous_edge = edge
        previous_input_ids = frontier
        previous_facts = facts
        frontier = _unique_object_ids(facts)
        if not frontier:
            return walk

    walk.final_ids = frontier
    return walk


def shared_ids(anchor_walks: list[Walk]) -> set[str]:
    """Nodes reached by every anchor walk (empty when any walk broke off)."""
    shared: set[str] = set(anchor_walks[0].final_ids)
    for walk in anchor_walks[1:]:
        shared = shared & set(walk.final_ids)
    return shared


async def run_plan(
    repository: GraphRepository, plan: MultiHopPlan, linked_anchors: list[LinkedEntity]
) -> list[Walk]:
    """Walk every anchor path, then (for a join with a tail) continue from the shared nodes.

    Returns the anchor walks in anchor order, followed by the tail walk when one ran.
    """
    walks: list[Walk] = []
    for anchor, path in zip(linked_anchors, plan.paths, strict=True):
        exclude: set[str] = set()
        if plan.mode == "chain" and path[-1].to_label == anchor.label:
            exclude = {anchor.id}
        walk = await walk_path(repository, anchor.label, [anchor.id], path, exclude, anchor=anchor)
        walks.append(walk)

    if plan.tail:
        join_ids = shared_ids(walks)
        if join_ids:
            tail_label = plan.tail[-1].to_label
            # "Which authors wrote A's papers using M" lists A's coauthors, not A again.
            exclude = {anchor.id for anchor in linked_anchors if anchor.label == tail_label}
            tail_walk = await walk_path(repository, plan.join_kind, sorted(join_ids), plan.tail, exclude)
            walks.append(tail_walk)
    return walks

# --- Catalog IDs as anchors ----------------------------------------------------------------


def catalog_id_mentions(question: str, records: list[EntityRecord]) -> list[EntityMention]:
    """Catalog node ids written in the question ("... của oa:A5012696718 ...").

    After an ambiguous name, the user is asked to re-ask with an id; this lets the multi-hop
    path accept that id as an anchor. Ids must appear as whole tokens.
    """
    question_norm = normalize_name(question)
    mentions: list[EntityMention] = []
    for record in records:
        record_id = record.id.casefold()
        if len(record_id) < MIN_ID_LENGTH or record_id not in question_norm:
            continue
        pattern = rf"(?<![\w:-]){re.escape(record_id)}(?![\w:-])"
        if re.search(pattern, question_norm):
            mentions.append(EntityMention(text=record.id, type=record.label))
    return mentions
