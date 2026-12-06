"""Global (corpus-level) questions: community-based summary of the whole corpus.

Why this module exists
----------------------
Questions such as "Các chủ đề nghiên cứu chính trong toàn bộ corpus là gì?" or "What are the
main themes across these papers?" name no entity. Every other route answers from ONE linked
node, and the fallbacks (concept linking, hybrid search) are top-k: they read the few papers
closest to the question. The answer to a global question is spread over the whole corpus, so
top-k retrieval finds nothing useful and the chatbot used to refuse or ask for a name.

What it does (the idea of Microsoft GraphRAG "global search", done deterministically)
-------------------------------------------------------------------------------------
1. `detect_global_question` (pure code, no LLM): decide whether the question is corpus-level
   and which part the user cares about most (themes, communities, or trends).
2. The repository reads every paper once with its Task/Method/Topic labels and author ids
   (one reviewed read-only Cypher template, `corpus_papers`).
3. `build_overview`:
   - assigns each paper to a Louvain co-authorship community (the community most of its
     authors belong to; communities come from the offline SNA snapshot also used by Atlas);
   - "map": builds a short report per large community (size, years, main tasks/methods,
     central authors, representative papers);
   - "reduce": ranks themes over the whole corpus by paper count AND by how many large
     communities work on them, and computes year-over-year trends.
4. `compose_overview_answer` writes the Vietnamese answer from those numbers only.

Pattern classification: community detection + per-community summaries + a reduce step is the
published GraphRAG approach (industry/research pattern). Doing the map/reduce with counting
code instead of LLM calls is a custom choice for this project: the local 0.6B model cannot
summarise hundreds of communities reliably, and every number here stays verifiable.
"""

from __future__ import annotations

from typing import Literal

from graphrag.intent_parser import grounding_form
from graphrag.models import EntityMention

GlobalFocus = Literal["themes", "communities", "trends"]

# --- Detection --------------------------------------------------------------------------
# All markers are diacritic-free (checked on `grounding_form`) and matched as whole words.

# A phrase that alone makes the question corpus-level.
STRONG_GLOBAL_PHRASES = (
    "chu de chinh",
    "chu de noi bat",
    "huong nghien cuu chinh",
    "cac huong nghien cuu",
    "cong dong nghien cuu",
    "nhom nghien cuu chinh",
    "xu huong nghien cuu chung",
    "tong quan corpus",
    "tong quan toan bo",
    "tong quan kho",
    "main themes",
    "major themes",
    "key themes",
    "main research themes",
    "main topics",
    "research communities",
    "research landscape",
)
# Words that say "the whole collection" ...
SCOPE_MARKERS = (
    "corpus",
    "toan bo",
    "tat ca cac bai",
    "tat ca bai",
    "kho bai bao",
    "kho du lieu",
    "ca kho",
    "nhin chung",
    "tong the",
    "tong quan",
    "buc tranh",
    "across",
    "overall",
    "whole",
    "entire",
    "these papers",
    "all papers",
    "all the papers",
)
# ... combined with words that ask for a theme, trend, or community summary.
THEME_MARKERS = (
    "chu de",
    "linh vuc",
    "huong nghien cuu",
    "huong nao",
    "xu huong",
    "cong dong",
    "nhom nghien cuu",
    "tap trung",
    "noi bat",
    "theme",
    "themes",
    "topic",
    "topics",
    "trend",
    "trends",
    "direction",
    "directions",
    "communities",
    "community",
    "focus",
    "summary",
    "summarize",
)
TREND_MARKERS = (
    "xu huong",
    "theo nam",
    "qua cac nam",
    "thay doi",
    "tang",
    "giam",
    "trend",
    "trends",
    "over time",
    "change",
    "changed",
    "evolve",
    "evolved",
    "grow",
    "growing",
)
COMMUNITY_MARKERS = (
    "cong dong",
    "nhom nghien cuu",
    "cum",
    "community",
    "communities",
    "cluster",
    "clusters",
    "group",
    "groups",
)
# Catalog names that are also ordinary words in a global question (observed: a Method node
# named "research"). Such a match does not make the question about one entity.
GENERIC_MENTION_WORDS = {
    "research",
    "nlp",
    "paper",
    "papers",
    "corpus",
    "theme",
    "themes",
    "topic",
    "topics",
    "trend",
    "trends",
    "community",
    "communities",
    "overview",
    "analysis",
    "data",
    "dataset",
    "english",
    "multilingual",
}


def _contains_word_phrase(normalized: str, phrase: str) -> bool:
    return f" {phrase} " in normalized


def _contains_any(normalized: str, phrases: tuple[str, ...]) -> bool:
    return any(_contains_word_phrase(normalized, phrase) for phrase in phrases)


def detect_global_question(question: str, catalog_mentions: list[EntityMention]) -> GlobalFocus | None:
    """Return the focus of a corpus-level question, or None for every other question.

    A question that names a real entity (an author, a paper, a specific method...) is a local
    question and keeps the normal flow, even when it also says "toàn bộ".
    """
    for mention in catalog_mentions:
        if grounding_form(mention.text) not in GENERIC_MENTION_WORDS:
            return None

    normalized = f" {grounding_form(question)} "
    is_strong = _contains_any(normalized, STRONG_GLOBAL_PHRASES)
    is_scoped_theme = _contains_any(normalized, SCOPE_MARKERS) and _contains_any(normalized, THEME_MARKERS)
    if not is_strong and not is_scoped_theme:
        return None

    if _contains_any(normalized, TREND_MARKERS):
        return "trends"
    if _contains_any(normalized, COMMUNITY_MARKERS):
        return "communities"
    return "themes"
