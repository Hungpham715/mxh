"""Environment-backed configuration with explicit fake/real profile validation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator


class Settings(BaseModel):
    app_mode: Literal["fake", "real"] = "fake"
    graph_provider: Literal["fake", "neo4j"] = "fake"
    llm_provider: Literal["fake", "ollama", "empiriolabs"] = "fake"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    web_port: int = Field(default=5173, ge=1, le=65535)
    frontend_origin: str = "http://localhost:5173"
    max_iterations: int = Field(default=5, ge=1, le=5)
    max_records_per_query: int = Field(default=100, ge=1, le=100)
    max_graph_hops: int = Field(default=5, ge=1, le=5)
    request_timeout_seconds: float = Field(default=120, gt=0, le=300)
    ollama_timeout_seconds: float = Field(default=120, gt=0, le=300)
    # Cap CPU threads per Ollama request: full 20-core inference saturated the laptop
    # (thermal/memory pressure, system freezes). 8 threads keeps the machine responsive.
    ollama_num_threads: int = Field(default=8, ge=1, le=64)
    entity_cache_ttl_seconds: int = Field(default=900, ge=30)
    fuzzy_score_threshold: float = Field(default=90, ge=0, le=100)
    fuzzy_score_margin: float = Field(default=8, ge=0, le=100)
    debug_traces: bool = True
    enable_sse: bool = True
    log_level: str = "INFO"
    neo4j_uri: str | None = None
    neo4j_username: str | None = None
    neo4j_password: str | None = None
    neo4j_database: str = "neo4j"
    neo4j_scope_id: str = "nlpgraph-v1"
    neo4j_enrichment_scope_id: str = "nlpgraph-enrich-v1"
    neo4j_vector_scope_id: str = "nlpgraph-vec-v1"
    # Hybrid (vector + keyword) fallback when the graph catalog cannot answer a content question.
    # The embed model must match offline/data/vectors/manifest.json.
    hybrid_search_enabled: bool = True
    ollama_embed_model: str = "bge-m3"
    hybrid_min_similarity: float = Field(default=0.52, ge=-1, le=1)
    hybrid_top_papers: int = Field(default=5, ge=1, le=10)
    # Keyword floor for full-text candidates: keep a chunk below the cosine floor when it matches at
    # least this share of the question keywords (and at least 2 of them). 0 = cosine floor only.
    hybrid_min_keyword_coverage: float = Field(default=0.6, ge=0, le=1)
    # Ranking: "rerank" (default: RRF + 0.70 cosine / 0.15 keywords / 0.15 RRF), "rrf" (RRF only), or
    # the two rankers of neo4j-graphrag's HybridCypherRetriever: "naive" (each index max-normalized,
    # max of both) and "linear" (hybrid_alpha * vector + (1 - hybrid_alpha) * full-text, max-normalized).
    hybrid_ranker: Literal["rerank", "rrf", "naive", "linear"] = "rerank"
    hybrid_alpha: float = Field(default=0.5, ge=0, le=1)
    # Graph expansion after hybrid ranking: Task/Method/Dataset/Topic nodes kept per paper (0 = off).
    hybrid_concepts_per_paper: int = Field(default=3, ge=0, le=10)
    # Hybrid as a supplement on the catalog path: after a catalog answer, also run hybrid search
    # and append the related passages (and their graph concepts) as extra context and citations.
    # Needs hybrid_search_enabled. False = hybrid runs only as the fallback, as before.
    hybrid_supplement: bool = True
    # LightRAG-style keyword extraction (TASK=QUERY_KEYWORDS): the LLM adds English terms to the
    # rule-based keywords so Vietnamese questions can use the full-text index. Ranking only.
    hybrid_llm_keywords: bool = False
    # Concept linking: when no catalog name matches, let the nearest papers (by abstract) vote
    # for the Task/Method/Dataset/Topic node they share, then answer from the graph.
    concept_link_enabled: bool = True
    # Seed floor is lower than the hybrid floor: a seed only votes, it is never shown; the vote
    # and specificity rules reject off-topic questions (0 wins on the out-of-scope check set).
    concept_min_similarity: float = Field(default=0.45, ge=-1, le=1)
    concept_seed_papers: int = Field(default=10, ge=1, le=30)
    concept_min_votes: int = Field(default=4, ge=1, le=30)
    concept_min_specificity: float = Field(default=0.10, gt=0, le=1)
    # Chatbot memory (docs/MEMORY_PLAN.md). Short-term + summary live in RAM per session_id.
    memory_enabled: bool = True
    memory_recent_messages: int = Field(default=8, ge=2, le=12)
    memory_session_ttl_seconds: float = Field(default=3600, gt=0)
    memory_max_sessions: int = Field(default=500, ge=1)
    # Semantic memory: verified facts per user_id. Empty path keeps facts in RAM only.
    semantic_memory_enabled: bool = True
    semantic_memory_path: Path | None = None
    semantic_memory_top_k: int = Field(default=3, ge=1, le=10)
    # Measured on bge-m3: related facts scored 0.57-0.73, unrelated up to 0.46.
    semantic_memory_min_similarity: float = Field(default=0.5, ge=-1, le=1)
    semantic_memory_max_facts: int = Field(default=200, ge=1)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3:0.6b"
    empiriolabs_api_key: str | None = None
    empiriolabs_model: str = "qwen3-5-4b"
    dataset_root: Path = Path("data")
    eval_output_dir: Path = Path("reports/eval")
    atlas_data_dir: Path = Path(__file__).resolve().parents[3] / "offline" / "output" / "analysis"

    @field_validator("semantic_memory_path", mode="before")
    @classmethod
    def empty_path_means_in_memory(cls, value: object) -> object:
        # `SEMANTIC_MEMORY_PATH=` in .env must mean "no file", not Path(".").
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def validate_profile(self) -> Settings:
        if self.app_mode == "fake":
            if self.graph_provider != "fake" or self.llm_provider != "fake":
                raise ValueError("APP_MODE=fake requires GRAPH_PROVIDER=fake and LLM_PROVIDER=fake")
            return self

        if self.graph_provider != "neo4j":
            raise ValueError("APP_MODE=real requires GRAPH_PROVIDER=neo4j")
        if self.llm_provider == "fake":
            raise ValueError("APP_MODE=real never falls back to the fake LLM")
        if not all((self.neo4j_uri, self.neo4j_username, self.neo4j_password)):
            raise ValueError("real mode requires NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD")
        if self.llm_provider == "empiriolabs" and not self.empiriolabs_api_key:
            raise ValueError("LLM_PROVIDER=empiriolabs requires EMPIRIOLABS_API_KEY")
        return self

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> Settings:
        if env_file is None:
            env_file = Path(__file__).resolve().parents[2] / ".env"
        load_dotenv(env_file, override=False)

        values: dict[str, object] = {}
        for field_name in cls.model_fields:
            env_name = field_name.upper()
            if env_name in os.environ:
                values[field_name] = os.environ[env_name]
        if values.get("app_mode") == "real" and "LOCAL" in os.environ:
            local = os.environ["LOCAL"].strip().lower()
            if local not in {"true", "false"}:
                raise ValueError("LOCAL must be true or false")
            values["llm_provider"] = "ollama" if local == "true" else "empiriolabs"
        return cls.model_validate(values)

    def public_dict(self) -> dict[str, object]:
        return {
            "mode": self.app_mode,
            "graph_provider": self.graph_provider,
            "llm_provider": self.llm_provider,
            "scope_id": self.neo4j_scope_id,
            "enrichment_scope_id": self.neo4j_enrichment_scope_id,
            "vector_scope_id": self.neo4j_vector_scope_id,
            "hybrid_search_enabled": self.hybrid_search_enabled,
            "concept_link_enabled": self.concept_link_enabled,
            "max_iterations": self.max_iterations,
            "max_records_per_query": self.max_records_per_query,
            "max_graph_hops": self.max_graph_hops,
            "memory_enabled": self.memory_enabled,
            "semantic_memory_enabled": self.semantic_memory_enabled,
            "debug_traces": self.debug_traces,
            "enable_sse": self.enable_sse,
        }
