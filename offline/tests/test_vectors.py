from itertools import pairwise

from src.vectors.chunking import (
    MAX_CHUNK_CHARS,
    build_chunks,
    split_sentences,
    window_sentences,
)
from src.vectors.load_vectors import _CHUNK_CYPHER


def test_split_sentences_keeps_abbreviations_and_drops_empty_text() -> None:
    assert split_sentences("") == []
    sentences = split_sentences("We use e.g. BERT here. Results improve. 3 tasks are studied.")
    assert sentences == ["We use e.g. BERT here.", "Results improve.", "3 tasks are studied."]


def test_windows_overlap_by_one_sentence_and_cover_every_sentence() -> None:
    sentences = [f"Sentence number {i} " + "x" * 200 + "." for i in range(6)]
    windows = window_sentences(sentences)
    assert len(windows) > 1
    for left, right in pairwise(windows):
        assert left[-1] == right[0]
    covered = {s for window in windows for s in window}
    assert covered == set(sentences)
    for window in windows:
        assert len(window) == 1 or sum(len(s) + 1 for s in window) <= MAX_CHUNK_CHARS


def test_single_long_sentence_still_makes_progress() -> None:
    windows = window_sentences(["y" * 5000, "Short end."])
    assert windows == [["y" * 5000], ["Short end."]]


def test_build_chunks_text_is_verbatim_abstract_span_and_ids_are_stable() -> None:
    papers = [{"id": "p:1", "title": "T", "year": 2024,
               "abstract": "First claim here. Second claim follows. Third one ends."}]
    chunks = build_chunks(papers)
    assert chunks[0]["id"] == "chunk:p:1#0"
    for chunk in chunks:
        assert chunk["text"] in papers[0]["abstract"]
        assert chunk["embed_input"].startswith("T\n")
    assert build_chunks(papers) == chunks
    assert build_chunks([{"id": "p:2", "title": "No abstract", "abstract": None}]) == []


def test_chunk_import_cypher_is_merge_only_and_scoped() -> None:
    upper = _CHUNK_CYPHER.upper()
    assert "DELETE" not in upper and "DROP" not in upper and "REMOVE" not in upper
    assert "c.scope_id = $scope" in _CHUNK_CYPHER
    assert "p.scope_id = $paper_scope" in _CHUNK_CYPHER
