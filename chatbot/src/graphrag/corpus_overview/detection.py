"""Global (corpus-level) questions: community-based summary of the whole corpus.

See the package facade for the full design note. Deterministic map/reduce counting;
every number in the answer stays verifiable against the graph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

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
    "bai toan nghien cuu pho bien",
    "mang nghien cuu chinh",
    "cac mang nghien cuu",
    "research areas",
    "research problems",
    "research directions",
    "research trends",
    "research themes",
    "key subjects",
    "author communities",
    "co authorship communities",
    "research groups",
    "high level overview",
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
    "all documents",
    "collection",
    "tap bai bao",
    "toan bo du lieu",
    "cac bai bao",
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
    "overview",
    "khai quat",
    "mang",
    "bai toan",
    "subjects",
    "areas",
    "problems",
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
    "declining",
    "gained",
    "over the years",
    "chuyen dich",
    "nong len",
    "nguoi di",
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
    # Observed live: these ordinary words are also Method/Task/Dataset node names.
    "question",
    "questions",
    "tell",
    "collect",
    "subject",
    "subjects",
    "attention",
    "large",
    "focus",
    "documents",
    "areas",
    "problems",
}
# A theme question that names a period of years ("từ 2023 đến 2025", "between 2023 and 2025")
# asks how themes changed, i.e. a trend.
YEAR_RANGE_PATTERN = re.compile(r"(?:19|20)\d\d (?:va|den|toi|and|to) (?:nam )?(?:19|20)\d\d")
YEAR_PATTERN = re.compile(r"(?<!\d)((?:19|20)\d\d)(?!\d)")
# "Chủ đề nào được nhiều nhóm nghiên cứu quan tâm" asks for a theme, even though it names groups.
ASKS_FOR_THEME = ("chu de nao", "which topics", "which themes", "what topics", "what themes")
# A sub-field question: "các bài VỀ RAG", "papers ABOUT Dialogue", "LIÊN QUAN ĐẾN RAG", "làm VỀ RAG".
DOMAIN_PHRASE_PATTERN = re.compile(
    r"(?:\bve|\babout|\blien quan den|\brelated to) ((?:[a-z0-9]+ ){0,3}?[a-z0-9]+)"
    r"(?= la gi| trong| in| across|$)"
)
# Only a synthesis request makes a sub-field question corpus-level ("các bài về X" alone is a list).
DOMAIN_SYNTHESIS_MARKERS = (
    "chu de chinh",
    "xu huong",
    "cong dong",
    "huong nghien cuu",
    "themes",
    "trends",
    "communities",
)
CONCEPT_TYPES = {"Task", "Method", "Topic", "Dataset"}
# Words that make a "về ..." phrase a question about themes, not the name of a sub-field.
NOT_A_DOMAIN_WORDS = {"gi", "nao", "what", "which", "chu", "de", "topic", "topics", "theme", "themes"}


@dataclass(frozen=True)
class GlobalQuestion:
    """A corpus-level question: what to lead with, and an optional year or sub-field filter."""

    focus: GlobalFocus
    year: int | None = None
    domain: str | None = None


def _contains_word_phrase(normalized: str, phrase: str) -> bool:
    return f" {phrase} " in normalized


def _contains_any(normalized: str, phrases: tuple[str, ...]) -> bool:
    return any(_contains_word_phrase(normalized, phrase) for phrase in phrases)
