# Evaluation workflow

1. Generate candidates from fake or read-only Neo4j.
2. Export CSV, review every label, import approved rows, and create entity-connected splits.
3. Train only on approved train/validation rows; keep test untouched.
4. Run B0 with `--max-iterations 1`, B1 with `--max-iterations 5`, and B2 only when a local adapter exists.
5. Open `summary.md` and `comparison.csv`; inspect per-case `predictions.jsonl` before drawing conclusions.

`--synthetic-smoke` validates plumbing only and writes an explicit non-benchmark banner. Metrics that lack
human labels are `not_measured`; this project does not manufacture factuality or hallucination scores.

## Human-like hop evaluation (real providers)

`query.txt` contains 30 manually worded Vietnamese questions: 3 normal, 3 out-of-scope, and 24 in-scope
questions split evenly across `single_hop`, `explicit_multi_hop`, and `implicit_multi_hop`. Expected facts
and citations are fetched from the live read-only Neo4j catalog, so these labels are source-validated silver,
not human gold.

```bash
uv run python scripts/build_humanlike_hop_dataset.py --execute
uv run python -m evaluation.run_eval \
  --dataset data/splits/humanlike_hop_eval_v1.jsonl \
  --allow-silver --provider ollama --graph neo4j --max-iterations 5 --page-size 100 \
  --output-dir reports/eval/real_humanlike_hops_v1
```

For each hop class, the report computes micro answer-token `Accuracy_Jaccard = TP / (TP + FP + FN)`,
precision, recall, and F1, plus route, intent, and status accuracy. Keep the three hop classes separate;
their different retrieval depth makes a pooled score insufficient for diagnosis.
