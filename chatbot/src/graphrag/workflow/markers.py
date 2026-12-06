"""Bounded graph-only RAG coordinator with live event streaming.

`run_events` is the single execution path: it yields (event_name, data) tuples *while* the
retrieval loop runs, so the SSE endpoint streams real progress. `run` consumes the same
generator and returns the final ChatResponse, keeping non-stream and stream semantics equal.
"""

from __future__ import annotations

from graphrag.intent_parser import (
    GRAPH_RELATION_MARKERS,
    grounding_form,
)

# Words that mark a question as being about research content, so an out-of-scope or unknown
# parse may still be answered from abstract text. Diacritic-free, checked on grounding_form.
RESEARCH_CONTENT_MARKERS = (
    *GRAPH_RELATION_MARKERS,
    "nghien cuu",
    "paper",
    "research",
    "study",
    "studies",
)
# Entity types whose "not found" can be a vocabulary gap (free-text topic or technique) rather
# than a wrong name. Author/Paper/Institution misses stay honest not_found answers.
HYBRID_FALLBACK_ENTITY_TYPES = {"Topic", "Method", "Dataset", "Task", "Unknown"}
# Hard cap on papers read for a global question. The v1 corpus has 1,091 papers; a larger
# corpus is reported as partial instead of returning silently wrong totals.
CORPUS_PAPER_LIMIT = 5000


# Vietnamese question words never seen inside a real paper title (0 of 2,766 Paper mentions in
# the held-out set). A "Paper" mention containing them is the whole question mis-typed as a title
# by the small parser, i.e. a content question, not a wrong title.
QUESTION_WORDS_IN_MENTION = (" bai bao ", " nghien cuu ", " nao ", " khong ", " nhung bai ")


def mention_is_question_text(mention_text: str) -> bool:
    normalized = f" {grounding_form(mention_text)} "
    return any(marker in normalized for marker in QUESTION_WORDS_IN_MENTION)


def asks_open_paper_search(question: str) -> bool:
    """Detect a request to find papers by subject instead of looking up a named title."""
    normalized = f" {grounding_form(question)} "
    openings = (
        " co bai nao ", " nhung bai nao ", " bai bao nao ",
        " cong trinh nao ", " nghien cuu nao ",
        " which papers ", " are there papers ", " papers about ",
    )
    return asks_research_content(question) and any(phrase in normalized for phrase in openings)


def asks_research_content(question: str) -> bool:
    normalized = f" {grounding_form(question)} "
    return any(f" {marker} " in normalized for marker in RESEARCH_CONTENT_MARKERS)
