# NLP/LLM research collaboration graph (nlpgraph-v1)

Reproducible pipeline: ACL Anthology + arXiv cs.CL metadata, OpenAlex DOI enrichment, rule-based topics,
8-file JSONL contract, Neo4j AuraDB graph (5 labels, 10 relationship types), author co-authorship network analysis,
evidence-based QA. Specification: `architecture.md`.

```
ACL XML + arXiv API --> data/raw (cached) --> OpenAlex /works/doi:<DOI> --> normalize (IDs, dedup, identity)
   --> topics (rules) --> data/processed/*.jsonl + manifest.json (sha256) --> validate
   --> derive 10 edge types (src/graph/derive.py) --> Neo4j AuraDB (MERGE, scope_id) --> analysis / QA
```

## Prerequisites
- Python 3.13 via `uv` (`uv sync`).
- `.env` (copy `.env.example`, never commit): `NEO4J_URI` (neo4j+s://), `NEO4J_USERNAME` (`NEO4J_USER` accepted),
  `NEO4J_PASSWORD`, `NEO4J_DATABASE`, optional `OPENALEX_API_KEY`, `OPENALEX_BASE_URL`, `CONTACT_EMAIL`.
  EmpirioLabs enrichment also requires `EMPIRIOLABS_API_KEY`. Vector import requires a local Ollama with `bge-m3`.

## CLI
```bash
uv sync
uv run pytest -q
uv run python -m src.cli fetch --config configs/scope.yaml       # cached, resumable
uv run python -m src.cli prepare --config configs/topics.yaml
uv run python -m src.cli validate --data data/processed
uv run python -m src.cli import --data data/processed --dry-run   # no writes; plan + storage estimate
uv run python -m src.cli preflight                                # read-only Aura check
uv run python -m src.cli import --data data/processed
uv run python -m src.cli idempotency --data data/processed        # re-import, compare counts
uv run python -m src.cli queries                                  # example Cypher with real results
uv run python -m src.cli analyze --out output/analysis [--source neo4j]
uv run python -m src.cli enrich --extractors rules,llm --workers 4
uv run python -m src.cli audit-enrichment
uv run python -m src.cli import-enrichment --dry-run
uv run python -m src.cli embed --model bge-m3       # resumable abstract chunks; requires Ollama
uv run python -m src.cli import-vectors --dry-run    # inspect plan before AuraDB writes
uv run python -m src.cli import-vectors              # create Chunk nodes and search indexes
uv run python -m src.cli sample --per-type 20 --seed 20261107 [--tag prefix]
uv run python -m src.cli score --labels evaluation/labels.csv [--tag prefix]
bash scripts/run_all.sh                                           # everything, with checkpoints
```
Exit codes: 0 ok, 1 error, 2 invalid snapshot, 3 Neo4j ownership conflict (nothing written), 4 count mismatch,
5 idempotency failure.

## Qwen3.5-4B enrichment snapshot (2026-12-09)

The EmpirioLabs run processed all 1,091 paper abstracts with `qwen3-5-4b`; the cache-backed final pass
completed every paper. The import snapshot in `data/enriched_empirio_4b_import/` was loaded to AuraDB scope
`nlpgraph-enrich-empirio4b-20261209` (4,958 Method/Dataset/Task nodes, 7,235 relationships, zero rejected edges).
Base and enrichment scopes stay separate; the chatbot's local `.env` selects the enrichment scope.

```bash
uv run python -m src.cli enrich --api-url https://api.empiriolabs.ai/v1 \
  --model qwen3-5-4b --workers 3 --out data/enriched_empirio_4b
uv run python -m scripts.version_enrichment data/enriched_empirio_4b \
  data/enriched_empirio_4b_import --scope nlpgraph-enrich-empirio4b-20261209 \
  --tag empirio4b-20261209
uv run python -m src.cli import-enrichment --data data/enriched_empirio_4b_import --dry-run
uv run python -m src.cli import-enrichment --data data/enriched_empirio_4b_import
```

Graph quality is measured with three deterministic, source-grounded checks: structural integrity
over all 30,971 base edges (0 invalid), a stratified 20-edges-per-type sample re-verified against
the cached raw ACL/arXiv/OpenAlex records (200/200 correct), and verbatim evidence grounding for
all 7,235 enrichment edges (9,270/9,270 evidence sentences found in their source abstracts).
Curated numbers stay local under `output/analysis/` (regenerable workpapers); method:
`../docs/enrichment_and_evaluation.md`. Evaluation workpapers (samples, per-row audits, scoring
runs) are regenerable and stay local; the evaluation CLI above reads them from `evaluation/`.

## Vector scope (hybrid retrieval)

`embed` chunks paper abstracts and caches `bge-m3` embeddings locally (`data/vectors/`, resumable);
`import-vectors` loads 3,676 Chunk nodes plus the `nlpgraph_chunk_embedding` (vector, 1024-dim cosine)
and `nlpgraph_chunk_text` (full-text) indexes into scope `nlpgraph-vec-v1`, linked to their papers.
The chatbot's hybrid branch queries these indexes.

## Data contract (schema_version 1)
`papers, authors, institutions, venues, paper_authors, affiliations, citations, paper_topics` (.jsonl) + `manifest.json`.
Details: `docs/schema.md`. Sources and selection: `docs/sources.md`, `configs/scope.yaml`.

## Cloud safety
Only `MERGE` on stable ids; every node/relationship gets `scope_id = nlpgraph-v1`; before writing, the importer refuses
if any of our ids exists without our scope_id; no DELETE/DROP anywhere in the code; batches of 300 with retry.

## Versioned outputs
- `data/processed/` canonical snapshot with SHA-256 manifest; `data/derived/` the 10 edge types
- `data/enriched_empirio_4b_import/` enrichment import payload
- `data/vectors/chunks.jsonl` + `manifest.json` chunk source and embedding manifest (embeddings themselves are regenerable, ignored)
- `../chatbot/data/atlas/` packaged Atlas snapshot: graph counts, author network (PageRank, Louvain,
  k-core), `knowledge_graph_small_world.json`, author papers and projection edges

`output/` (analysis workpapers, PNG figures, import plans and reports, quality summaries) is
regenerable by the pipeline and stays local, not packaged in the repository.

Raw crawl cache, extractor working output, LLM caches, and generated reports are regenerable and ignored by Git.

## Data scope
The corpus is a configured sample of 1,091 NLP/LLM papers (2023–2025); `CITES` edges are citations
inside this corpus (26). Topic assignment uses precision-first rules. Affiliation edges record
evidence on specific papers. Network statistics and evaluation numbers are always reported with
their snapshot and sample size.