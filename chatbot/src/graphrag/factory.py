"""Build application dependencies at one explicit boundary."""

from __future__ import annotations

from graphrag.answer import GroundedAnswerGenerator
from graphrag.concept_linking import ConceptLinker
from graphrag.corpus_overview import AuthorCommunity, load_author_communities
from graphrag.embeddings import FakeEmbedder, OllamaEmbedder
from graphrag.entity_linking import EntityLinker
from graphrag.graph.fake_graph import FAKE_AUTHOR_COMMUNITIES, FakeGraphRepository
from graphrag.graph.neo4j_readonly import Neo4jReadOnlyRepository
from graphrag.hybrid import HybridRetriever
from graphrag.intent_parser import IntentParser
from graphrag.llm.empiriolabs import EmpirioLabsProvider
from graphrag.llm.fake import FakeLLMProvider
from graphrag.llm.ollama_cpu import OllamaProvider
from graphrag.memory import build_memory_manager
from graphrag.next_step import NextStepDecider
from graphrag.planner import Planner
from graphrag.query_keywords import QueryKeywordExtractor
from graphrag.settings import Settings
from graphrag.workflow import GraphRAGWorkflow


def build_dependencies(settings: Settings):
    if settings.llm_provider == "fake":
        llm = FakeLLMProvider()
    elif settings.llm_provider == "ollama":
        llm = OllamaProvider(
            settings.ollama_base_url,
            settings.ollama_model,
            settings.ollama_timeout_seconds,
            settings.ollama_num_threads,
        )
    else:
        assert settings.empiriolabs_api_key is not None
        llm = EmpirioLabsProvider(
            settings.empiriolabs_api_key,
            settings.empiriolabs_model,
            settings.request_timeout_seconds,
        )

    if settings.graph_provider == "fake":
        repository = FakeGraphRepository()
    else:
        assert settings.neo4j_uri is not None
        assert settings.neo4j_username is not None
        assert settings.neo4j_password is not None
        repository = Neo4jReadOnlyRepository(
            uri=settings.neo4j_uri,
            username=settings.neo4j_username,
            password=settings.neo4j_password,
            database=settings.neo4j_database,
            scope_id=settings.neo4j_scope_id,
            enrichment_scope_id=settings.neo4j_enrichment_scope_id,
            cache_ttl_seconds=settings.entity_cache_ttl_seconds,
            timeout_seconds=settings.request_timeout_seconds,
            vector_scope_id=settings.neo4j_vector_scope_id,
        )

    # Fake mode gets the deterministic embedder; real mode always uses the real model and
    # never falls back to fake vectors.
    if settings.app_mode == "fake":
        embedder = FakeEmbedder()
    else:
        embedder = OllamaEmbedder(
            settings.ollama_base_url, settings.ollama_embed_model, settings.ollama_timeout_seconds
        )

    hybrid_retriever = None
    if settings.hybrid_search_enabled:
        keyword_extractor = None
        if settings.hybrid_llm_keywords:
            keyword_extractor = QueryKeywordExtractor(llm)
        hybrid_retriever = HybridRetriever(
            repository,
            embedder,
            min_similarity=settings.hybrid_min_similarity,
            top_papers=settings.hybrid_top_papers,
            min_keyword_coverage=settings.hybrid_min_keyword_coverage,
            ranker=settings.hybrid_ranker,
            alpha=settings.hybrid_alpha,
            concepts_per_paper=settings.hybrid_concepts_per_paper,
            keyword_extractor=keyword_extractor,
        )

    concept_linker = None
    if settings.concept_link_enabled:
        concept_linker = ConceptLinker(
            repository,
            embedder,
            min_similarity=settings.concept_min_similarity,
            seed_papers=settings.concept_seed_papers,
            min_votes=settings.concept_min_votes,
            min_specificity=settings.concept_min_specificity,
        )

    # Louvain communities for global questions: the offline SNA snapshot in real mode (the same
    # one Atlas shows), the simulated fixture in fake mode.
    if settings.graph_provider == "fake":
        author_communities = {
            author_id: AuthorCommunity(community_id=community_id, name=name, pagerank=pagerank)
            for author_id, (community_id, name, pagerank) in FAKE_AUTHOR_COMMUNITIES.items()
        }
    else:
        author_communities = load_author_communities(settings.atlas_data_dir / "author_metrics.csv")

    parser = IntentParser(llm)
    linker = EntityLinker(repository, settings.fuzzy_score_threshold, settings.fuzzy_score_margin)
    planner = Planner(settings.max_records_per_query)
    answer_generator = GroundedAnswerGenerator(llm)
    next_step_decider = NextStepDecider(llm, settings.max_records_per_query)
    memory = build_memory_manager(settings, llm, embedder)
    workflow = GraphRAGWorkflow(
        settings,
        repository,
        parser,
        linker,
        planner,
        answer_generator,
        next_step_decider,
        hybrid_retriever,
        concept_linker,
        author_communities,
        memory,
    )
    return llm, repository, workflow
