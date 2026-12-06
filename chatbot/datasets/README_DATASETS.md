# Dataset generation

- `data/synthetic/`: deterministic fixtures for the synthetic smoke gate (`scripts/eval_synthetic.sh`).
- `data/generated/`: candidate questions generated from the live graph; regenerable, ignored by Git.
- `schema.py`: `QuestionCase` contract with explicit provenance and review-status label levels.
- `generate_from_graph/`: builds candidate cases from graph entities, one per catalogued query action.
- `io.py`: JSONL/CSV helpers shared with `evaluation/`.

Every evaluation report states its label level (synthetic, silver, source-reviewed, human-reviewed);
levels are never mixed. See `../evaluation/run_eval.py`.