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

from dataclasses import dataclass

# Rows fetched per step. Hop rows are internal working data (one row per edge), so this is far
# larger than the page of displayed answers: totals ("Có N cơ quan") must be exact even when
# only the first page is listed. The whole graph has ~6,100 authorship and ~4,300 affiliation


HOP_ROW_LIMIT = 20000
# In "what do these anchors share" questions, each anchor may be at most this far from the
# node type they share, and the walk after the shared node ("tail") at most this long.
MAX_INTERSECTION_PATH_STEPS = 2
MAX_TAIL_STEPS = 2
# Shortest catalog id accepted as an anchor (ids look like "oa:A5012696718", "method:rl-based").
MIN_ID_LENGTH = 6

# Relations that have no hop template (citations, author-to-author paths). A question using
# them is left to the existing catalog actions.
UNSUPPORTED_RELATION_WORDS = (
    "trích dẫn",
    "cite",
    "citation",
    "liên hệ",
    "kết nối",
    "đường đi",
    "path",
)


@dataclass(frozen=True)
class HopEdge:
    """One step type over the graph schema; `name` is the key in HOP_TEMPLATES."""

    name: str
    from_label: str
    to_label: str
    # The type word this step satisfies. Equal to `to_label`, except the coauthor step,
    # which satisfies "Coauthor" (an Author reached through COAUTHORED_WITH).
    covers: str


# Order matters only to break ties between equally short paths (first one wins).
HOP_EDGES: tuple[HopEdge, ...] = (
    HopEdge("author_to_paper", "Author", "Paper", "Paper"),
    HopEdge("paper_to_author", "Paper", "Author", "Author"),
    HopEdge("author_to_coauthor", "Author", "Author", "Coauthor"),
    HopEdge("author_to_institution", "Author", "Institution", "Institution"),
    HopEdge("institution_to_author", "Institution", "Author", "Author"),
    HopEdge("paper_to_method", "Paper", "Method", "Method"),
    HopEdge("method_to_paper", "Method", "Paper", "Paper"),
    HopEdge("paper_to_dataset", "Paper", "Dataset", "Dataset"),
    HopEdge("dataset_to_paper", "Dataset", "Paper", "Paper"),
    HopEdge("paper_to_task", "Paper", "Task", "Task"),
    HopEdge("task_to_paper", "Task", "Paper", "Paper"),
    HopEdge("paper_to_topic", "Paper", "Topic", "Topic"),
    HopEdge("topic_to_paper", "Topic", "Paper", "Paper"),
    HopEdge("paper_to_venue", "Paper", "Venue", "Venue"),
    HopEdge("venue_to_paper", "Venue", "Paper", "Paper"),
)

# Not used by path search: it replaces `paper_to_author` when the question asks for the first
# author only (see `_use_first_author`).
FIRST_AUTHOR_EDGE = HopEdge("paper_to_first_author", "Paper", "Author", "Author")

# A chain that equals an existing dedicated template is left to that template.
NATIVE_CHAINS = {("author_to_coauthor", "author_to_institution")}
