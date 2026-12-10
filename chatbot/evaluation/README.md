# Evaluation workflow

Two complementary checks, never mixed:

1. **Synthetic smoke** — `bash scripts/eval_synthetic.sh` regenerates deterministic fixture cases
   (`datasets.generate_from_graph --provider fake`) and runs the full workflow on them. This validates
   plumbing only; the report carries an explicit synthetic banner.
2. **Real consistency runs** — the live workflow answers questions against AuraDB and every
   `answer_values` set is compared with source-validated reference values on the same scope.
   Run workpapers stay under `reports/eval/`; `scripts/capture_real_demo.py` captures bounded demo evidence.

`evaluation/run_eval.py` scores any case file and prints its label level on every report
(synthetic, silver/source-validated, source-reviewed, human-reviewed). Levels are never pooled.

## Metrics

For each case group the report computes micro answer-value `Accuracy_Jaccard = TP / (TP + FP + FN)`,
precision, recall, and F1, plus route, intent, and status accuracy. Hop classes are reported separately
because their retrieval depth differs.

Runtime answers are natural Vietnamese prose, but every factual value is embedded verbatim from the
executed Cypher result and exposed as `answer_values`. Answer-content metrics score these canonical
values, so the conversational wrapper neither inflates nor deflates factual correctness;
`answer_surface_token_f1` scores the full prose and is reported separately for transparency.

Grounding guard: for short answers (≤ 8 values) the runtime may accept LLM-composed prose only when
every canonical value appears verbatim within a small wrapper budget; long lists always use the
deterministic composer (natural intro, numbered values, conversational closing). Citations are
server-derived from graph records in all cases.

## Benchmark 600 câu (local / global)

`evaluation/benchmarks/local_global_600.jsonl` — 200 câu local (một thực thể), 200 câu multi-hop
(bridge/intersection theo kiểu HotPotQA) và 200 câu global (tổng hợp toàn corpus, theo năm, theo mảng).
Câu hỏi sinh theo mẫu từ graph với seed cố định; mọi đáp án tham chiếu ("gold") lấy từ một truy vấn
Cypher read-only trực tiếp trên cùng scope, không lấy từ chatbot. Bộ held-out 56 câu
(`local_global_heldout_56.jsonl`) diễn đạt tự nhiên, viết trước khi chạy, dùng để đo khả năng khái quát.

Chạy thật (cần API thật đang chạy):

    uv run uvicorn graphrag.api:app --port 8000
    uv run python -m evaluation.run_benchmark600
    uv run python -m evaluation.run_benchmark600 --questions benchmarks/local_global_heldout_56.jsonl --output-dir reports/eval/heldout_56

Runner ghi từng đáp án ngay khi nhận (resume được), chấm full-match và xuất `metrics.json`:
`accuracy_all` / `accuracy_local` / `accuracy_global`, `precision`, `recall`, `f1`.