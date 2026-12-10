"""Run the local/global benchmark against the live chatbot API and score every answer.

Needs the real API (Neo4j Aura + the configured LLM profile) running, e.g. on port 8000:
    uv run uvicorn graphrag.api:app --port 8000
    uv run python -m evaluation.run_benchmark600                  # resumes where it stopped
    uv run python -m evaluation.run_benchmark600 --rescore        # re-score saved answers only
    uv run python -m evaluation.run_benchmark600 \
        --questions benchmarks/local_global_heldout_56.jsonl --output-dir reports/eval/heldout_56

Each answer is appended to <output-dir>/results.jsonl as soon as it arrives, so a stopped
run can resume. Scored rows land in scored.jsonl, the report in metrics.json.

Public metrics: accuracy_all / accuracy_local / accuracy_global (full-match pass rate;
"local" groups the single-entity and multi-hop graph questions, "global" the corpus-level
ones) plus micro-style mean precision / recall / F1 over the measurable answer values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from evaluation.benchmark_scoring import SCORERS

HERE = Path(__file__).parent
ORDER = {"global": 0, "multihop": 1, "local": 2}  # fast routes first


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compact_response(response: dict) -> dict:
    return {
        "status": response.get("status"),
        "retrieval_mode": response.get("retrieval_mode"),
        "route": response.get("route"),
        "parsed_intent": response.get("parsed_intent"),
        "parse_source": response.get("parse_source"),
        "llm_calls": response.get("llm_calls"),
        "facts_count": response.get("facts_count"),
        "answer": response.get("answer"),
        "answer_values": response.get("answer_values") or [],
        "sources": [
            {"paper_id": s.get("paper_id"), "title": s.get("title")}
            for s in response.get("sources") or []
        ],
        "trace_actions": [step.get("action") for step in response.get("trace") or []],
    }


def ask_all(questions: list[dict], results_file: Path, api_url: str, page_size: int) -> None:
    done_ids = {row["id"] for row in load_jsonl(results_file)}
    pending = [question for question in questions if question["id"] not in done_ids]
    print(f"{len(done_ids)} done, {len(pending)} to ask", flush=True)

    with httpx.Client(timeout=300) as client, results_file.open("a", encoding="utf-8") as handle:
        for number, question in enumerate(pending, start=1):
            started = time.perf_counter()
            try:
                reply = client.post(
                    api_url,
                    json={"question": question["question"], "debug": True, "page_size": page_size},
                )
                reply.raise_for_status()
                response = compact_response(reply.json())
            except httpx.HTTPError as error:
                response = {"status": "error", "answer": f"HTTP error: {error}"}
            seconds = round(time.perf_counter() - started, 2)

            row = {"id": question["id"], "seconds": seconds, "response": response}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"[{number}/{len(pending)}] {question['id']} {seconds}s "
                f"{response.get('status')} {response.get('retrieval_mode')}",
                flush=True,
            )


def score_all(questions: list[dict], results_file: Path, output_dir: Path) -> list[dict]:
    answers = {row["id"]: row for row in load_jsonl(results_file)}
    scored = []
    for question in questions:
        row = answers.get(question["id"])
        if row is None:
            continue
        result = SCORERS[question["check"]](question, row["response"])
        scored.append({**question, "seconds": row["seconds"], **result, "response": row["response"]})

    with (output_dir / "scored.jsonl").open("w", encoding="utf-8") as handle:
        for row in scored:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return scored


def _group(rows: list[dict]) -> dict:
    n = len(rows)
    passed = sum(bool(row.get("passed")) for row in rows)
    recalls = [row["recall"] for row in rows if row.get("recall") is not None]
    precisions = [row["precision"] for row in rows if row.get("precision") is not None]
    return {
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / n, 4) if n else None,
        "mean_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "mean_precision": round(sum(precisions) / len(precisions), 4) if precisions else None,
        "precision_measured_on": len(precisions),
    }


def compute_metrics(scored: list[dict], questions_path: Path, api_url: str) -> dict:
    overall = _group(scored)
    local = _group([row for row in scored if row["kind"] in ("local", "multihop")])
    global_group = _group([row for row in scored if row["kind"] == "global"])
    by_kind = {
        kind: _group([row for row in scored if row["kind"] == kind])
        for kind in ("local", "multihop", "global")
    }
    precision = overall["mean_precision"]
    recall = overall["mean_recall"]
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision and recall
        else 0.0
    )
    return {
        "metrics": {
            "accuracy_all": overall["pass_rate"],
            "accuracy_local": local["pass_rate"],
            "accuracy_global": global_group["pass_rate"],
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "groups": {"overall": overall, "local": local, "global": global_group, "by_kind": by_kind},
        "cases": len(scored),
        "dataset": questions_path.name,
        "dataset_sha256": hashlib.sha256(questions_path.read_bytes()).hexdigest(),
        "api_url": api_url,
        "run_timestamp": datetime.now(UTC).isoformat(),
        "scoring": (
            "Full match per case: status answered/partial, every gold value present "
            "(recall 1.0) and no extra answer_values (precision 1.0 when measurable). "
            "Global cases additionally require the graph_global route, the asked-for "
            "section first, and exact source-verified counts."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=HERE / "benchmarks/local_global_600.jsonl")
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "reports/eval/local_global_600")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000/api/chat")
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--rescore", action="store_true", help="only re-score saved answers")
    args = parser.parse_args()

    questions = load_jsonl(args.questions)
    questions.sort(key=lambda question: (ORDER[question["kind"]], question["id"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_file = args.output_dir / "results.jsonl"
    if not args.rescore:
        ask_all(questions, results_file, args.api_url, args.page_size)
    scored = score_all(questions, results_file, args.output_dir)
    report = compute_metrics(scored, args.questions, args.api_url)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for kind, group in report["groups"]["by_kind"].items():
        print(f"{kind}: {group['passed']}/{group['n']}")
    print("metrics:", json.dumps(report["metrics"], ensure_ascii=False))
    print(f"wrote {args.output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()