"""Remove a conversational lead-in before code-owned routing.

"Quick question: What are the main themes…?" and "Cho mình hỏi: …" carry no meaning, but their
words can match catalog names (observed: Method nodes named "TELL", a Task named "question"),
and a matched name made a corpus-level question look like a question about one entity.
Routing reads the question without the lead-in; the LLM parse still sees the full question.

Pattern classification: normalizing user input before rule-based routing is a standard
technique; the phrase list is a custom choice for this chatbot's users.
"""

from __future__ import annotations

import re

CONVERSATIONAL_PREFIX = re.compile(
    r"^\s*(?:quick question|please tell me|can you tell me|could you tell me|tell me"
    r"|cho (?:mình|tôi|em) hỏi|(?:mình|tôi|em) muốn biết|xin hỏi|hỏi nhanh)"
    r"\s*[:,\-–]?\s*",
    re.IGNORECASE,
)


def strip_conversational_prefix(question: str) -> str:
    """Return the question without a leading "Quick question:" / "Cho mình hỏi:" phrase."""
    stripped = CONVERSATIONAL_PREFIX.sub("", question, count=1)
    if not stripped.strip():
        return question
    return stripped
