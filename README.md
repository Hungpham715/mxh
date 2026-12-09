# NLP Research Graph Atlas

A sampled ACL Anthology and arXiv research network with an AuraDB knowledge graph, social network analysis, and a GraphRAG chatbot.

| Directory | Purpose |
|---|---|
| [`offline/`](offline/README.md) | Collect, normalize, enrich, import, and analyze the graph |
| [`chatbot/`](chatbot/README.md) | Answer cited questions and explore the graph in the Atlas UI |
| [`docs/`](docs/README.md) | Short technical reports, evaluation scope, and slide corrections |

The base snapshot has 1,091 papers, 5,430 authors, and 600 institutions. Qwen3.5-4B enrichment (Method/Dataset/Task) is stored in a separate AuraDB scope, and 3,676 abstract chunks with `bge-m3` embeddings power hybrid retrieval. Source-grounded quality checks (structural integrity, source-record verification, evidence grounding) are reported in [`docs/enrichment_and_evaluation.md`](docs/enrichment_and_evaluation.md).

## Run the chatbot

```bash
cd chatbot
cp .env.example .env
bash scripts/setup.sh
bash scripts/check_env.sh
bash scripts/dev.sh
```

The example profile uses simulated data. To use AuraDB with raw Qwen3.5-4B, set `APP_MODE=real`, `GRAPH_PROVIDER=neo4j`, `LOCAL=false`, and the `NEO4J_*` and `EMPIRIOLABS_API_KEY` values in the local ignored `.env`. Details are in the chatbot README.
