import json
from argparse import Namespace

import pytest

from datasets.generate_from_graph import generate
from datasets.io import write_models
from evaluation.compare import compare
from evaluation.metrics import (
    GOLD_LEVELS,
    factual_set_score,
    percentile,
    precision_recall_f1,
    summarize,
    token_f1,
)
from evaluation.run_eval import evaluate, write_report


def test_metric_formulas() -> None:
    score = precision_recall_f1({"a", "b"}, {"b", "c"})
    assert score == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert token_f1("Graph evidence", "graph evidence") == 1.0
    assert factual_set_score("Beta; Alpha.", "Alpha; Beta") == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
    }
    assert factual_set_score("Alpha", "Alpha; Beta")["recall"] == 0.5
    assert percentile([1, 2, 3, 4, 5], 0.95) == 5
    assert "nonhuman_source_review" in GOLD_LEVELS


def test_hop_metrics_are_separate_and_use_jaccard_accuracy() -> None:
    rows = []
    for hop_type in ("single_hop", "explicit_multi_hop", "implicit_multi_hop"):
        rows.append(
            {
                "hop_type": hop_type,
                "latency_ms": 10,
                "status_match": True,
                "query_template_match": True,
                "expected_status": "answered",
                "expected_route": "graph_qa",
                "expected_intent": "author_papers",
                "expected_entity_mentions": [],
                "expected_entity_ids": [],
                "expected_paper_ids": [],
                "expected_source_urls": [],
                "expected_answer": "alpha beta",
                "predicted_paper_ids": [],
                "answer_exact_match": False,
                "answer_token_f1": 0.5,
                "template_id": f"humanlike.{hop_type}.v1",
                "prediction": {
                    "answer": "alpha gamma",
                    "status": "answered",
                    "route": "graph_qa",
                    "parsed_intent": "author_papers",
                    "parse_source": "llm",
                    "parsed_entities": [],
                    "linked_entities": [],
                    "sources": [],
                    "stop_reason": "sufficient",
                    "iterations_used": 1,
                    "truncated": False,
                },
            }
        )
    metrics = summarize(rows, label_level="silver")
    for hop_type in ("single_hop", "explicit_multi_hop", "implicit_multi_hop"):
        prefix = f"hop_{hop_type}"
        assert metrics[f"{prefix}_cases"] == 1
        assert metrics[f"{prefix}_accuracy_jaccard"] == pytest.approx(1 / 3)
        assert metrics[f"{prefix}_precision"] == 0.5
        assert metrics[f"{prefix}_recall"] == 0.5
        assert metrics[f"{prefix}_f1"] == 0.5


@pytest.mark.asyncio
async def test_synthetic_eval_runs_real_pipeline_and_writes_banner(tmp_path) -> None:
    cases = await generate(provider="fake", seed=42, limit=4, execute=False)
    dataset = tmp_path / "synthetic.jsonl"
    write_models(dataset, cases)
    args = Namespace(
        dataset=dataset,
        synthetic_smoke=True,
        provider="fake",
        graph="fake",
        max_iterations=5,
        seed=42,
    )
    summary, rows = await evaluate(args)
    assert summary["synthetic_smoke_only"] is True
    assert summary["metrics"]["cases"] == 4
    assert len(rows) == 4
    output_dir = tmp_path / "report"
    write_report(output_dir, summary, rows)
    assert "SYNTHETIC SMOKE ONLY" in (output_dir / "summary.md").read_text()


def test_compare_marks_absent_b2_not_run(tmp_path) -> None:
    base = {
        "synthetic_smoke_only": False,
        "dataset_sha256": "same",
        "metrics": {"query_template_accuracy": 0.5, "answer_token_f1": 0.4},
    }
    b0 = tmp_path / "b0.json"
    b1 = tmp_path / "b1.json"
    b0.write_text(json.dumps(base))
    b1.write_text(json.dumps(base))
    result = compare(b0, b1, None)
    assert result["B2_sft_iterative"] == "not_run"


def test_compare_rejects_mixed_datasets(tmp_path) -> None:
    b0 = tmp_path / "b0.json"
    b1 = tmp_path / "b1.json"
    b0.write_text(json.dumps({"synthetic_smoke_only": False, "dataset_sha256": "a", "metrics": {}}))
    b1.write_text(json.dumps({"synthetic_smoke_only": False, "dataset_sha256": "b", "metrics": {}}))
    with pytest.raises(ValueError, match="same held-out dataset"):
        compare(b0, b1, None)


def test_canonical_answer_text_prefers_server_values() -> None:
    from evaluation.metrics import canonical_answer_text

    prediction = {"answer": "Dạ, em xin trả lời: A; B.", "answer_values": ["A", "B"]}
    assert canonical_answer_text(prediction) == "A; B"
    # Older runs without the field fall back to the raw answer text.
    assert canonical_answer_text({"answer": "A; B"}) == "A; B"


def test_hop_scores_ignore_conversational_wrapper() -> None:
    from evaluation.metrics import summarize

    row = {
        "case_id": "c1",
        "hop_type": "single_hop",
        "template_id": "author_papers.v1",
        "expected_answer": "Paper One; Paper Two",
        "expected_entity_mentions": [],
        "expected_entity_ids": [],
        "expected_paper_ids": [],
        "expected_source_urls": [],
        "predicted_paper_ids": [],
        "expected_status": "answered",
        "expected_route": "graph_qa",
        "expected_intent": "author_papers",
        "status_match": True,
        "query_template_match": True,
        "answer_exact_match": True,
        "answer_token_f1": 1.0,
        "latency_ms": 10.0,
        "prediction": {
            "answer": "Dạ, em xin trả lời câu này: An Nguyen có 2 bài: Paper One; Paper Two.",
            "answer_values": ["Paper One", "Paper Two"],
            "status": "answered",
            "route": "graph_qa",
            "parsed_intent": "author_papers",
            "parse_source": "llm",
            "stop_reason": "sufficient",
            "iterations_used": 1,
            "truncated": False,
            "sources": [],
            "linked_entities": [],
            "parsed_entities": [],
        },
    }
    summary = summarize([row], label_level="silver")
    assert summary["hop_single_hop_f1"] == 1.0
    assert summary["answer_factual_set_f1"] == 1.0
    # The surface metric sees the wrapper and is honestly lower than the content metric.
    assert summary["answer_surface_token_f1"] < 1.0
