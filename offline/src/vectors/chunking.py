"""Split paper abstracts into small, overlapping sentence windows (deterministic)."""
from __future__ import annotations

import hashlib
import re
from typing import Any

VECTOR_SCOPE_ID = "nlpgraph-vec-v1"
CHUNKER_VERSION = "sentence-window-v1"

# A chunk grows sentence by sentence until it passes this size; the last sentence of one
# chunk is repeated as the first sentence of the next so no claim is cut at a boundary.
MAX_CHUNK_CHARS = 600
OVERLAP_SENTENCES = 1

# Split after . ! ? when followed by whitespace and an upper-case letter, digit or quote.
# Simple on purpose: abstracts are clean English prose; "e.g. the" stays one sentence.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_ABBREVIATIONS = ("e.g.", "i.e.", "et al.", "vs.", "fig.", "eq.", "sec.", "cf.")


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    sentences: list[str] = []
    for part in _SENTENCE_BOUNDARY.split(cleaned):
        part = part.strip()
        if not part:
            continue
        # "e.g. BERT" or "et al. 2023" is not a sentence end: glue the piece back on.
        previous_is_abbreviation = bool(sentences) and sentences[-1].casefold().endswith(_ABBREVIATIONS)
        if previous_is_abbreviation:
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences


def window_sentences(sentences: list[str], max_chars: int = MAX_CHUNK_CHARS,
                     overlap: int = OVERLAP_SENTENCES) -> list[list[str]]:
    """Greedy sentence packing with a fixed sentence overlap between neighbouring windows."""
    windows: list[list[str]] = []
    start = 0
    while start < len(sentences):
        current: list[str] = []
        length = 0
        index = start
        while index < len(sentences):
            sentence = sentences[index]
            if current and length + len(sentence) + 1 > max_chars:
                break
            current.append(sentence)
            length += len(sentence) + 1
            index += 1
        windows.append(current)
        if index >= len(sentences):
            break
        # Step back by `overlap` sentences, but always move forward at least one sentence.
        start = max(index - overlap, start + 1)
    return windows


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def build_chunks(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per chunk: id, paper_id, ordinal, text, title, year, and the embedding input."""
    chunks: list[dict[str, Any]] = []
    for paper in sorted(papers, key=lambda row: row["id"]):
        abstract = paper.get("abstract") or ""
        title = paper.get("title") or ""
        windows = window_sentences(split_sentences(abstract))
        for ordinal, window in enumerate(windows):
            text = " ".join(window)
            # The title is part of the embedding input so a short chunk still carries topic
            # context; the stored `text` stays a verbatim abstract span for citation.
            embed_input = f"{title}\n{text}" if title else text
            chunks.append({
                "id": f"chunk:{paper['id']}#{ordinal}",
                "paper_id": paper["id"],
                "ordinal": ordinal,
                "text": text,
                "title": title,
                "year": paper.get("year"),
                "embed_input": embed_input,
                "text_sha": text_sha(embed_input),
                "chunker_version": CHUNKER_VERSION,
            })
    return chunks
