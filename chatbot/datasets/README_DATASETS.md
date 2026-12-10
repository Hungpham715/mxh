# Dataset generation

- `data/synthetic/`: deterministic fixtures for the synthetic smoke gate (`scripts/eval_synthetic.sh`).
- `data/atlas/`: packaged Atlas snapshot (graph counts, author network, knowledge-graph small-world).
- `../evaluation/benchmarks/`: versioned benchmark question sets (600 local/global + 56 held-out).
- `schema.py`: `QuestionCase` contract with explicit provenance and review-status label levels.
- `generate_from_graph/`: builds candidate cases from graph entities, one per catalogued query action.
- `io.py`: JSONL/CSV helpers shared with `evaluation/`.

Candidate generation and review workpapers (`data/generated/`, `data/reviewed/`, `data/splits/`)
are regenerable local artifacts, kept outside the repository; `generate_from_graph` recreates
them on demand. Fine-tune training payloads and adapters are not part of this project: both
answer modes run raw models.

Every evaluation report states its label level (synthetic, silver, source-reviewed, human-reviewed);
levels are never mixed. See `../evaluation/run_eval.py`.