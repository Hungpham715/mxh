"""Global (corpus-level) questions: community-based summary of the whole corpus.

See the package facade for the full design note. Deterministic map/reduce counting;
every number in the answer stays verifiable against the graph.
"""

from __future__ import annotations

from graphrag.corpus_overview.detection import (
    ASKS_FOR_THEME,
    COMMUNITY_MARKERS,
    CONCEPT_TYPES,
    DOMAIN_PHRASE_PATTERN,
    DOMAIN_SYNTHESIS_MARKERS,
    GENERIC_MENTION_WORDS,
    NOT_A_DOMAIN_WORDS,
    SCOPE_MARKERS,
    STRONG_GLOBAL_PHRASES,
    THEME_MARKERS,
    TREND_MARKERS,
    YEAR_PATTERN,
    YEAR_RANGE_PATTERN,
    GlobalFocus,
    GlobalQuestion,
    _contains_any,
)
from graphrag.intent_parser import grounding_form
from graphrag.models import EntityMention


def detect_global_question(question: str, catalog_mentions: list[EntityMention]) -> GlobalFocus | None:
    """Return the focus of a corpus-level question, or None for every other question."""
    detected = detect_global_scope(question, catalog_mentions)
    if detected is None:
        return None
    return detected.focus


def detect_global_scope(question: str, catalog_mentions: list[EntityMention]) -> GlobalQuestion | None:
    """Return the corpus-level question (focus + optional year / sub-field), or None.

    A question that names a real entity (an author, a paper...) is a local question and keeps
    the normal flow, even when it also says "toàn bộ". The one exception is a sub-field named
    as a Task/Method/Topic/Dataset inside a synthesis request ("xu hướng của các bài về
    Dialogue"): that is a global question restricted to the sub-field.
    """
    normalized = f" {grounding_form(question)} "
    specific_mentions = [
        mention for mention in catalog_mentions if grounding_form(mention.text) not in GENERIC_MENTION_WORDS
    ]
    domain = _domain_of(normalized, specific_mentions)
    if specific_mentions and domain is None:
        return None

    is_strong = _contains_any(normalized, STRONG_GLOBAL_PHRASES)
    is_scoped_theme = _contains_any(normalized, SCOPE_MARKERS) and _contains_any(normalized, THEME_MARKERS)
    if not is_strong and not is_scoped_theme and domain is None:
        return None

    focus = _global_focus(normalized)
    year = None
    years = set(YEAR_PATTERN.findall(normalized))
    if focus != "trends" and len(years) == 1:
        year = int(next(iter(years)))
    return GlobalQuestion(focus=focus, year=year, domain=domain)


def _global_focus(normalized: str) -> GlobalFocus:
    if _contains_any(normalized, TREND_MARKERS) or YEAR_RANGE_PATTERN.search(normalized):
        return "trends"
    if _contains_any(normalized, ASKS_FOR_THEME):
        return "themes"
    if _contains_any(normalized, COMMUNITY_MARKERS):
        return "communities"
    return "themes"


def _domain_of(normalized: str, specific_mentions: list[EntityMention]) -> str | None:
    """The sub-field a synthesis question is restricted to, or None.

    Every named entity must be a Task/Method/Topic/Dataset (an author or a paper keeps the
    question local). The sub-field is the catalog name when one matched, else the words after
    "về / about / liên quan đến" (catches acronyms such as "RAG" that match no node name).
    """
    if not _contains_any(normalized, DOMAIN_SYNTHESIS_MARKERS):
        return None
    if any(mention.type not in CONCEPT_TYPES for mention in specific_mentions):
        return None
    match = DOMAIN_PHRASE_PATTERN.search(normalized.strip())
    if match is None:
        return None
    phrase = match.group(1)
    if specific_mentions:
        longest = max(specific_mentions, key=lambda mention: len(mention.text))
        if grounding_form(longest.text) != phrase:
            return None
        return longest.text
    if phrase in GENERIC_MENTION_WORDS or phrase in {"corpus", "du lieu", "kho"}:
        return None
    # "làm về chủ đề gì" asks for the themes; it does not name a sub-field.
    phrase_words = set(phrase.split())
    if phrase_words & NOT_A_DOMAIN_WORDS:
        return None
    return phrase.upper() if len(phrase) <= 5 else phrase
