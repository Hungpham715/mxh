"""Unit tests for the local/global benchmark scoring contract."""

from evaluation.benchmark_scoring import (
    SCORERS,
    score_comparison_count,
    score_comparison_year,
    score_contains_text,
    score_global,
    score_global_domain,
    score_global_year,
    score_set,
    score_yes_no_set,
)
from evaluation.run_benchmark600 import compute_metrics


def _response(answer: str, values: list[str] | None = None, status: str = "answered", **extra) -> dict:
    return {"status": status, "answer": answer, "answer_values": values or [], "sources": [], **extra}


def test_set_full_match_passes_and_extra_values_fail() -> None:
    question = {"gold": ["Paper One", "Paper Two"]}
    good = _response("Paper One; Paper Two", ["Paper One", "Paper Two"])
    assert score_set(question, good)["passed"]
    extra = _response("Paper One; Paper Two; Paper Three", ["Paper One", "Paper Two", "Paper Three"])
    assert not score_set(question, extra)["passed"]
    missing = _response("Paper One", ["Paper One"])
    assert not score_set(question, missing)["passed"]


def test_contains_text_needs_answered_status() -> None:
    question = {"gold": ["HUST"]}
    assert score_contains_text(question, _response("Làm việc tại HUST."))["passed"]
    assert not score_contains_text(question, _response("HUST", status="not_found"))["passed"]


def test_comparison_year_and_count() -> None:
    question = {"gold": ["Paper A"], "gold_detail": {"Paper A": 2023}}
    assert score_comparison_year(question, _response("Bài sớm hơn là Paper A (2023)."))["passed"]
    assert not score_comparison_year(question, _response("Paper A (2024)."))["passed"]
    count_question = {"gold": ["An"], "gold_detail": {"An": 5, "Binh": 3}}
    assert score_comparison_count(count_question, _response("An nhiều hơn: An 5 bài, Binh 3 bài."))["passed"]
    assert not score_comparison_count(count_question, _response("An nhiều hơn."))["passed"]


def test_yes_no_set_accepts_clear_no() -> None:
    assert score_yes_no_set({"gold": []}, _response("", status="not_found"))["passed"]
    assert score_yes_no_set({"gold": []}, _response("Không có bài viết chung."))["passed"]
    assert not score_yes_no_set({"gold": []}, _response("Có 2 bài."))["passed"]


def test_global_requires_route_focus_and_counts() -> None:
    question = {"expected_focus": "themes", "gold": [["Reasoning", 175]]}
    answer = "Chủ đề chính:\n1. Reasoning: 175 bài\n\nXu hướng theo năm (2023: 1)."
    good = _response(answer, retrieval_mode="graph_global")
    assert score_global(question, good)["passed"]
    assert not score_global(question, _response(answer, retrieval_mode="graph"))["passed"]
    wrong_count = _response(answer.replace("175", "170"), retrieval_mode="graph_global")
    assert not score_global(question, wrong_count)["passed"]


def test_global_year_and_domain() -> None:
    year_question = {"year": 2024, "gold": [["Reasoning", 52]]}
    answer = "Xu hướng theo năm\n- Reasoning (2023: 37, 2024: 52, 2025: 86; +13.4 điểm %)"
    assert score_global_year(year_question, _response(answer))["passed"]
    domain_question = {"domain": "RAG"}
    scoped = "Tổng quan mảng «RAG»: 27 bài.\n\nChủ đề chính (theo nhãn Task):\n1. RAG: 27 bài"
    assert score_global_domain(domain_question, _response(scoped))["passed"]
    generic = "Tổng quan toàn corpus: 1091 bài.\n\nChủ đề chính:\n1. Reasoning: 175 bài"
    assert not score_global_domain(domain_question, _response(generic))["passed"]


def test_every_check_has_a_scorer() -> None:
    assert set(SCORERS) == {
        "set", "contains_text", "comparison_year", "comparison_count",
        "yes_no_set", "global", "global_year", "global_domain",
    }


def test_compute_metrics_groups_local_and_global(tmp_path) -> None:
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    scored = [
        {"kind": "local", "passed": True, "recall": 1.0, "precision": 1.0},
        {"kind": "multihop", "passed": False, "recall": 0.5, "precision": 1.0},
        {"kind": "global", "passed": True},
    ]
    report = compute_metrics(scored, dataset, "http://test/api/chat")
    metrics = report["metrics"]
    assert metrics["accuracy_all"] == round(2 / 3, 4)
    assert metrics["accuracy_local"] == 0.5
    assert metrics["accuracy_global"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.75
    assert metrics["f1"] == round(2 * 1.0 * 0.75 / 1.75, 4)