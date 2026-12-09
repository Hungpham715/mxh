# NLP Research Graph Chatbot

This application answers questions about the paper, author, institution, venue, topic, method, dataset, and task graph. It follows catalogued, read-only Cypher queries and cites the papers behind each returned fact. The Atlas view shows the graph analysis snapshot built by `offline/`.

## Run locally

Requirements: Python 3.12, `uv`, Node.js, and npm.

```bash
cd chatbot
cp .env.example .env
bash scripts/setup.sh
bash scripts/check_env.sh
bash scripts/dev.sh
```

Open `http://127.0.0.1:5173`. The example profile uses deterministic sample data and labels it as simulated.

## Run against AuraDB

Set `APP_MODE=real`, `GRAPH_PROVIDER=neo4j`, and the `NEO4J_*` connection values in the local `.env`. The base and enrichment scope IDs must match the imported graph. Use `LOCAL=true` for a raw Qwen3 Ollama model, or `LOCAL=false` with `EMPIRIOLABS_API_KEY` for raw Qwen3.5-4B. The key stays in the ignored `.env` file. `MAX_GRAPH_HOPS=5` bounds both planned graph walks and author paths.

For hybrid abstract retrieval, import vectors with the `offline/` pipeline and pull the same `bge-m3` embedding model into Ollama. Disable `HYBRID_SEARCH_ENABLED` and `CONCEPT_LINK_ENABLED` when vectors are unavailable. Real provider errors are returned; the app does not substitute simulated results.

```bash
bash scripts/check_env.sh
bash scripts/smoke_neo4j.sh
bash scripts/smoke_ollama.sh  # LOCAL=true only
bash scripts/dev.sh
```

The API is at `http://127.0.0.1:8000`. See [operations](docs/OPERATIONS.md) for deployment details and [architecture](architecture.md) for the query flow.

## Quality gates

```bash
uv run pytest -q
uv run ruff check .
npm --prefix ui run test
npm --prefix ui run build
bash scripts/eval_synthetic.sh
```

The evaluation scripts report their data source and review status. Simulated and source-reviewed cases are development checks of retrieval consistency against the same graph scope.
