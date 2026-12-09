# Acceptance report — 2026-12-09

## Executed gates

| Check | Result | Evidence |
|---|---|---|
| Python tests (chatbot) | PASS | `uv run pytest -q`: 352 tests passed after the module-package refactor |
| Python tests (offline) | PASS | `uv run pytest -q`: 137 tests passed |
| Python lint | PASS | `uv run ruff check .` |
| UI tests and build | PASS | `npm --prefix ui run test` (2 tests); `npm --prefix ui run build` |
| Synthetic workflow | PASS | `bash scripts/eval_synthetic.sh`; deterministic fixture, explicit synthetic banner |
| EmpirioLabs model | PASS | `/api/health` llm ready; live completions with `qwen3-5-4b` |
| AuraDB | PASS | Base scope 7,134 nodes; enrichment scope 4,958 nodes / 7,235 relationships; vector scope 3,676 chunks, both search indexes ONLINE |
| Real UI and API | PASS | UI `GET /` 200; `/api/health` ok; `/api/chat` answered via `graph_multi_hop` |
| Heterogeneous multi-hop questions | PASS | exact against same-scope Cypher (live run, graph multi-hop route); numbers in `../../docs/chatbot_evaluation.md` |
| Five-hop graph walk | PASS | Task → Paper → Author → Coauthor → Paper → Dataset; datasets with sources |
| Hybrid retrieval gate | PASS | in-scope research questions accepted with relevant papers; off-scope questions refused; RRF+rerank ranking verified on check queries |
| Local Qwen3 Ollama profile | PASS | `LOCAL=true` live AuraDB question answered with paper sources |
| Real demo capture | PASS | `scripts/capture_real_demo.py --out reports/demo`: 8 cases, contract_pass true, API profile, enrichment scope `nlpgraph-enrich-empirio4b-20261209` |

The multi-hop check measures graph query consistency against direct read-only Cypher on the same
database. Routing cues for author-path ("đường kết nối") and coauthor-affiliation wording were
verified live on both profiles after the update.

## Runtime configuration used

`APP_MODE=real`, `GRAPH_PROVIDER=neo4j`, `LOCAL=false` (Qwen3.5-4B EmpirioLabs), base scope
`nlpgraph-v1`, enrichment scope `nlpgraph-enrich-empirio4b-20261209`, vector scope `nlpgraph-vec-v1`,
`MAX_GRAPH_HOPS=5`. Hybrid retrieval and concept linking are enabled with a local Ollama `bge-m3`
embedding model. The application runs at `http://127.0.0.1:5173` (API `http://127.0.0.1:8000`).