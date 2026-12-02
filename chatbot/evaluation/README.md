# Evaluation workflow

1. Generate candidates from fake or read-only Neo4j.
2. Export CSV, review every label, import approved rows, and create entity-connected splits.
3. Train only on approved train/validation rows; keep test untouched.
4. Run B0 with `--max-iterations 1`, B1 with `--max-iterations 5`, and B2 only when a local adapter exists.
5. Open `summary.md` and `comparison.csv`; inspect per-case `predictions.jsonl` before drawing conclusions.

`--synthetic-smoke` validates plumbing only and writes an explicit non-benchmark banner. Metrics that lack
human labels are `not_measured`; this project does not manufacture factuality or hallucination scores.

## Human-like hop evaluation (real providers)

`query.txt` contains 30 manually worded Vietnamese questions in labelled sections: 3 normal,
3 out-of-scope, and 8 questions per hop class (`single_hop`, `explicit_multi_hop`,
`implicit_multi_hop`). Questions never refer to "the database/corpus" — they read like natural
research questions. The current evaluation dataset `humanlike_hop_eval_v3.jsonl` holds 306 cases:
the same 6 conversation cases plus **100 questions per hop class** (v2 with 50/hop is kept for
reference). Expected facts and citations are fetched from the live read-only Neo4j catalog, so
these labels are source-validated silver, not human gold. Explicit multi-hop pairs are verified
to have a shortest coauthor path of at least 2 hops (direct coauthor pairs are single-hop and
excluded); the AUTHOR_PATH template breaks shortest-path ties deterministically by name order.

```bash
uv run python scripts/build_humanlike_hop_dataset_v2.py --execute --per-hop 100 \
  --case-prefix humanlike-v3 --out data/splits/humanlike_hop_eval_v3.jsonl
uv run python -m evaluation.run_eval \
  --dataset data/splits/humanlike_hop_eval_v3.jsonl \
  --allow-silver --provider ollama --graph neo4j --max-iterations 5 --page-size 100 \
  --output-dir reports/eval/real_humanlike_hops_v7
```

For each hop class, the report computes micro answer-value `Accuracy_Jaccard = TP / (TP + FP + FN)`,
precision, recall, and F1, plus route, intent, and status accuracy. Keep the three hop classes separate;
their different retrieval depth makes a pooled score insufficient for diagnosis.

### Answer-content vs answer-surface metrics

Runtime answers are natural Vietnamese prose, but every factual value is embedded verbatim from the
executed Cypher result and exposed as `answer_values` on the response. Answer-content metrics
(`answer_exact_match`, `answer_token_f1`, `answer_factual_set_*`, all `hop_*` metrics) score these
canonical values against the silver labels, so the conversational wrapper neither inflates nor
deflates factual correctness. `answer_surface_token_f1` scores the full prose against the canonical
values and is lower by design; it is reported for transparency, not as a correctness target.
Older predictions without `answer_values` fall back to scoring the raw answer text.

For short answers (<= 8 values) the runtime may accept LLM-composed prose, but only when every
canonical value appears verbatim and the prose stays within a small wrapper budget; long lists
always use the deterministic composer, which renders them as numbered lines after a natural
intro and a conversational closing (never a dry info-only dump). This guards completeness and
grounding, not full semantic verification — LLM-judge factuality/hallucination metrics remain
`not_measured`.
