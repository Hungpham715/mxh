# GraphRAG chatbot architecture

```text
React/Vite UI
  -> FastAPI POST /api/chat or POST SSE /api/chat/stream
  -> IntentParser (fake / Ollama Qwen3 / EmpirioLabs Qwen3.5)
  -> EntityLinker (exact ID/name, then in-memory RapidFuzz catalog)
  -> Planner (validated intent -> QueryStep whitelist)
  -> GraphRepository (synthetic fixture or Neo4j execute_read)
  -> EvidenceNormalizer (stable fact IDs, paper proof, URL validation)
  -> bounded workflow (delta before merge, fingerprint, max five iterations)
  -> GroundedAnswerGenerator
  -> server-owned citations and trace
```

One query execution is one iteration. Entity-catalog loading, health checks, parsing, and answer generation are
not retrieval iterations. Heterogeneous multi-hop walks (Author, Paper, Institution, Venue, Topic, Method,
Dataset, Task) are bounded by `MAX_GRAPH_HOPS=5`. The model never emits Cypher: it may emit only a validated
intent/arguments object, and Python chooses a developer-owned template.

## Retrieval paths

- Catalog path: parameterized, scope-filtered read-only templates over the base and enrichment scopes.
- Multi-hop path: schema-guided walks up to five edges, with the evidence papers carried at every step.
- Hybrid path: `bge-m3` query embedding against the `nlpgraph_chunk_embedding` vector index plus the
  `nlpgraph_chunk_text` full-text index, reranked and expanded to concept nodes; every hit keeps its paper source.

## Boundaries

- `llm/`: three substitutable providers (fake, Ollama, EmpirioLabs). Real failures remain errors; there is no
  silent fake fallback.
- `graph/`: repository boundary isolating synthetic tests from Neo4j sessions and resource lifecycle.
- `cypher_templates/`: parameterized, scope-filtered read-only queries; enrichment queries require their Paper
  endpoints to remain in the base scope.
- `workflow/`: explicit state machine rather than LangGraph/agents/tool calling.
- `hybrid/`, `multi_hop/`: retrieval paths with the same evidence and citation contract as the catalog.
- `evidence.py`: facts and citations are derived from graph records, never model prose.

The repository and provider boundaries are industry-standard dependency boundaries. FastAPI lifespan and Pydantic
request validation are framework conventions. The bounded state machine, action fingerprint, and paper-evidence
intersection are custom project choices needed by this graph's semantics. They add some code, but keep query
authority and stopping rules reviewable.