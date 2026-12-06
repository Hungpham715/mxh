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
