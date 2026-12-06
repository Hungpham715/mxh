from graphrag.evidence import EvidenceNormalizer, build_citations


def test_invalid_source_does_not_become_fact_or_citation() -> None:
    facts = EvidenceNormalizer().normalize(
        [
            {
                "subject_id": "author:an",
                "predicate": "AUTHORED",
                "object_id": "paper:bad",
                "value": {"name": "Bad", "sources": []},
                "paper_ids": ["paper:bad"],
                "source_url": "javascript:alert(1)",
                "year": 2024,
                "title": "Bad",
            }
        ]
    )
    assert facts == []
    assert build_citations(facts) == []


def test_citations_are_deduplicated_and_claim_linked() -> None:
    records = [
        {
            "subject_id": "author:an",
            "predicate": "AUTHORED",
            "object_id": "paper:rag",
            "value": {
                "name": "Graph Evidence for NLP",
                "sources": [
                    {
                        "paper_id": "paper:rag",
                        "title": "Graph Evidence for NLP",
                        "url": "https://example.org/papers/rag",
                    }
                ],
            },
            "paper_ids": ["paper:rag"],
            "source_url": "https://example.org/papers/rag",
            "year": 2024,
            "title": "Graph Evidence for NLP",
        }
    ]
    facts = EvidenceNormalizer().normalize(records)
    citations = build_citations([facts[0], facts[0]])
    assert len(citations) == 1
    assert citations[0].paper_id == "paper:rag"
    assert citations[0].claim_ids == [facts[0].fact_id]


def _method_fact_record(name: str, evidence_texts: list[str]) -> dict:
    return {
        "subject_id": "paper:gqa",
        "predicate": "USES_METHOD",
        "object_id": "method:" + name.lower(),
        "value": {
            "name": name,
            "evidence_texts": evidence_texts,
            "sources": [
                {
                    "paper_id": "paper:gqa",
                    "title": "Cost-Optimal GQA",
                    "url": "https://example.org/papers/gqa",
                }
            ],
        },
        "paper_ids": ["paper:gqa"],
        "source_url": "https://example.org/papers/gqa",
        "year": 2025,
        "title": "Cost-Optimal GQA",
    }


def test_citation_carries_claim_level_evidence_span() -> None:
    sentence = "We study grouped-query attention (GQA) for long contexts."
    record = _method_fact_record("GQA", [sentence, sentence])
    facts = EvidenceNormalizer().normalize([record])

    citations = build_citations([facts[0], facts[0]])

    evidence = citations[0].evidence
    assert len(evidence) == 1  # duplicate sentence and duplicate fact collapse to one span
    span = evidence[0]
    assert span.claim == "GQA"
    assert span.paper_id == "paper:gqa"
    assert span.sentence == sentence
    assert sentence[span.start : span.end] == "GQA"


def test_evidence_span_without_verbatim_claim_has_no_offsets() -> None:
    sentence = "We tune configurations of grouped attention."
    facts = EvidenceNormalizer().normalize([_method_fact_record("GQA configuration", [sentence])])

    span = build_citations(facts)[0].evidence[0]

    assert span.sentence == sentence
    assert span.start is None
    assert span.end is None
