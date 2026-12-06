"""The generate() pipeline and repository construction for graph dataset generation.

`generate` walks planned Specs, executes each against the graph repository, and turns the
verified facts into candidate QuestionCase rows. `build_repository` picks the fake or
read-only Neo4j backend. `_answer_from_facts` joins fact object names into gold answers.
"""

from __future__ import annotations

import random

from datasets.generate_from_graph.specs import (
    _legacy_specs,
    _sampled_specs,
    _unique_name_entities,
)
from datasets.generate_from_graph.templates import QUESTION_TEMPLATES, QUESTION_VARIANTS
from datasets.schema import (
    ExpectedCitations,
    ExpectedFacts,
    ExpectedQuery,
    QuestionCase,
    ReviewStatus,
)
from graphrag.evidence import EvidenceNormalizer, build_citations
from graphrag.graph.fake_graph import FakeGraphRepository
from graphrag.graph.neo4j_readonly import Neo4jReadOnlyRepository
from graphrag.models import QueryStep
from graphrag.settings import Settings


def _answer_from_facts(facts) -> str:
    """Join the human-readable object names of each fact, de-duplicated, order preserved."""
    names: list[str] = []
    seen: set[str] = set()
    for fact in facts:
        value = fact.value if isinstance(fact.value, dict) else {}
        name = value.get("abstract") if fact.predicate == "PAPER_ABSTRACT" else value.get("name")
        if name is None:
            name = fact.object_id
        if name is None:
            continue
        text = str(name)
        if text not in seen:
            seen.add(text)
            names.append(text)
    return "; ".join(names)


async def generate(
    provider: str,
    seed: int,
    limit: int,
    execute: bool,
    per_action: int = 0,
    snapshot_version: str | None = None,
) -> list[QuestionCase]:
    if provider == "neo4j" and not execute:
        raise ValueError("Neo4j generation is read-only but still requires explicit --execute")
    repository = await build_repository(provider)
    rng = random.Random(seed)
    normalizer = EvidenceNormalizer()
    try:
        catalog = await repository.entity_catalog()
        by_label: dict[str, list] = {}
        for entity in catalog:
            by_label.setdefault(entity.label, []).append(entity)

        authors = by_label.get("Author", [])
        papers = by_label.get("Paper", [])
        topics = by_label.get("Topic", [])
        institutions = by_label.get("Institution", [])
        methods = by_label.get("Method", [])
        datasets = by_label.get("Dataset", [])
        tasks = by_label.get("Task", [])

        if per_action > 0:
            authors = _unique_name_entities(authors)
            papers = _unique_name_entities(papers)
            topics = _unique_name_entities(topics)
            institutions = _unique_name_entities(institutions)
            methods = _unique_name_entities(methods)
            datasets = _unique_name_entities(datasets)
            tasks = _unique_name_entities(tasks)
            specs = _sampled_specs(
                authors,
                papers,
                topics,
                institutions,
                methods,
                datasets,
                tasks,
                per_action,
                rng,
            )
        else:
            specs = _legacy_specs(authors, papers, topics, institutions, methods, datasets, tasks)

        cases: list[QuestionCase] = []
        for spec in specs:
            if len(cases) >= limit:
                break
            step = QueryStep(action=spec.action, params=spec.params, expected_fields=[], limit=100)
            result = await repository.execute(step)
            facts = normalizer.normalize(result.records)
            fact_dicts = [fact.model_dump(mode="json") for fact in facts]
            citations = build_citations(facts)
            answer = _answer_from_facts(facts)
            if result.truncated:
                status = "partial"
            elif facts:
                status = "answered"
            else:
                status = "not_found"
            entity_ids = [str(value) for key, value in spec.params.items() if key.endswith("_id")]
            templates = (
                QUESTION_VARIANTS[spec.action] if per_action > 0 else (QUESTION_TEMPLATES[spec.action],)
            )

            for variant_index, template in enumerate(templates, start=1):
                if len(cases) >= limit:
                    break
                case_index = len(cases) + 1
                question = template.format(**spec.values)
                cases.append(
                    QuestionCase(
                        case_id=f"generated-{seed}-{case_index:05d}",
                        question=question,
                        expected_route="graph_qa",
                        expected_status=status,
                        expected_query=ExpectedQuery(
                            intent=spec.action.value,
                            entity_ids=entity_ids,
                            params=spec.params,
                        ),
                        expected_facts=ExpectedFacts(
                            predicates=[fact.predicate for fact in facts],
                            object_ids=[fact.object_id for fact in facts if fact.object_id is not None],
                            answer=answer,
                        ),
                        expected_citations=ExpectedCitations(
                            paper_ids=[citation.paper_id for citation in citations],
                            source_urls=[citation.url for citation in citations],
                        ),
                        entity_mentions=spec.mentions,
                        filters=spec.filters,
                        verified_facts=fact_dicts,
                        scope_id="nlpgraph-v1",
                        snapshot_version=(
                            snapshot_version
                            or ("synthetic-v1" if provider == "fake" else "live-readonly-unversioned")
                        ),
                        template_id=f"{spec.action.value}.v{variant_index}",
                        group_id="|".join(sorted(entity_ids)) or spec.action.value,
                        seed=seed,
                        review_status=ReviewStatus.NEEDS_REVIEW,
                        provenance={
                            "provider": provider,
                            "records": len(result.records),
                            "truncated": result.truncated,
                            "query_fingerprint": step.fingerprint,
                            "validation_level": "candidate_generation_query",
                        },
                    )
                )
        return cases
    finally:
        await repository.close()


async def build_repository(provider: str):
    if provider == "fake":
        return FakeGraphRepository()
    settings = Settings.from_env()
    if settings.graph_provider != "neo4j":
        raise ValueError("Set APP_MODE=real and GRAPH_PROVIDER=neo4j for live generation")
    assert settings.neo4j_uri and settings.neo4j_username and settings.neo4j_password
    return Neo4jReadOnlyRepository(
        settings.neo4j_uri,
        settings.neo4j_username,
        settings.neo4j_password,
        settings.neo4j_database,
        settings.neo4j_scope_id,
        settings.neo4j_enrichment_scope_id,
        settings.entity_cache_ttl_seconds,
        settings.request_timeout_seconds,
    )
