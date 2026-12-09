# External services and profiles

| Profile | Graph | Answer model | Required values |
|---|---|---|---|
| Simulated | Built-in fixture | Deterministic fake | `APP_MODE=fake`, `GRAPH_PROVIDER=fake`, `LLM_PROVIDER=fake` |
| Local real | AuraDB | Raw Qwen3 via Ollama | `APP_MODE=real`, `GRAPH_PROVIDER=neo4j`, `LOCAL=true`, `NEO4J_*`, `OLLAMA_MODEL` |
| API real | AuraDB | Raw Qwen3.5-4B via EmpirioLabs | `APP_MODE=real`, `GRAPH_PROVIDER=neo4j`, `LOCAL=false`, `NEO4J_*`, `EMPIRIOLABS_API_KEY` |

The API model ID is `qwen3-5-4b` and the Chat Completions endpoint is `https://api.empiriolabs.ai/v1/chat/completions` ([provider documentation](https://docs.empiriolabs.ai/models/qwen3-5-4b)). Store credentials only in the ignored local `.env` or environment variables. Use a Neo4j read-only database user; query code alone is not an access control boundary.

Hybrid abstract retrieval and concept linking additionally require imported vector/full-text indexes and a local Ollama `bge-m3` embedding model, even when `LOCAL=false` selects the API for answers. Set `HYBRID_SEARCH_ENABLED=false` and `CONCEPT_LINK_ENABLED=false` if those indexes or Ollama are unavailable. A real provider error is surfaced, not replaced with fake data.
