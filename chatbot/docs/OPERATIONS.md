# Operations

## Setup

From `chatbot/`, copy `.env.example` to `.env`, choose one profile in `docs/EXTERNAL_DEPENDENCIES.md`, run `bash scripts/setup.sh`, `bash scripts/check_env.sh`, then `bash scripts/dev.sh`. UI: `http://127.0.0.1:5173`; API: `http://127.0.0.1:8000`.

## Checks

Run `uv run pytest -q`, `uv run ruff check .`, `npm --prefix ui run test`, `npm --prefix ui run build`, and `bash scripts/eval_synthetic.sh`. The synthetic evaluation exercises control flow only. `bash scripts/smoke_neo4j.sh` verifies the live graph; `bash scripts/smoke_ollama.sh` checks the local model when `LOCAL=true`.

## Troubleshooting

- AuraDB connection error: check TLS URI, database name, scope IDs, read-only user, and network access.
- Ollama unavailable: start `ollama serve` and pull the configured model. Hybrid retrieval also needs `bge-m3`.
- API unavailable: check `EMPIRIOLABS_API_KEY`, model ID, quota, and service status; do not put key values in logs.
- No enrichment results: check `NEO4J_ENRICHMENT_SCOPE_ID` against the import report.
- Port conflict: set `API_PORT` or `WEB_PORT` in `.env`.

The server only executes catalogued read queries with parameters. Give the database account read-only permissions. Do not commit `.env`, local logs, or downloaded external repositories.
