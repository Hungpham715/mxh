"""Normalize graph rows into stable facts and server-owned citations."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import ValidationError

from graphrag.models import Citation, EvidenceSpan, GraphFact
from graphrag.models.chat import AnswerGraph, AnswerGraphEdge, AnswerGraphNode
from graphrag.models.graph import LinkedEntity


class EvidenceNormalizer:
    def normalize(self, records: list[dict[str, Any]]) -> list[GraphFact]:
        facts: list[GraphFact] = []
        for record in records:
            canonical = json.dumps(record, sort_keys=True, ensure_ascii=False, default=str)
            fact_id = hashlib.sha256(canonical.encode()).hexdigest()[:20]
            try:
                fact = GraphFact(
                    fact_id=fact_id,
                    subject_id=str(record["subject_id"]),
                    predicate=str(record["predicate"]),
                    object_id=str(record["object_id"]) if record.get("object_id") is not None else None,
                    value=record.get("value"),
                    paper_ids=[str(item) for item in (record.get("paper_ids") or [])],
                    source_url=record.get("source_url"),
                    year=record.get("year"),
                    title=record.get("title"),
                    claim_type="graph_fact",
                    limitations=self._limitations(str(record["predicate"])),
                )
            except (KeyError, ValidationError, TypeError, ValueError):
                continue
            facts.append(fact)
        return facts

    @staticmethod
    def _limitations(predicate: str) -> list[str]:
        if predicate == "SEMANTIC_MATCH":
            return ["Ranked by text relevance to the question; not an exhaustive or labelled set."]
        if "AFFILIAT" in predicate:
            return ["Affiliation is evidenced on a specific paper; it is not current employment."]
        if "CIT" in predicate:
            return ["Citation coverage is limited to papers inside this sampled corpus."]
        if "TOPIC" in predicate or "LABELLED" in predicate:
            return ["Topic labels are precision-first and missing labels do not imply absence."]
        if any(marker in predicate for marker in ("METHOD", "DATASET", "EVALUATED_ON", "TASK")):
            return ["This relation was text-mined from an abstract; absence is not evidence of non-use."]
        return ["Result is limited to the sampled 2023-2025 corpus."]


def _evidence_spans(fact: GraphFact, paper_id: str) -> list[EvidenceSpan]:
    """Claim-level evidence for one enrichment fact (USES_METHOD, EVALUATED_ON, ...).

    The claim is the fact's display name. Each evidence sentence was already verified as a
    verbatim abstract substring offline, so here we only locate the claim inside it.
    Facts without `evidence_texts` (author, venue, citation facts) return an empty list.
    """
    if not isinstance(fact.value, dict):
        return []
    claim = fact.value.get("name")
    sentences = fact.value.get("evidence_texts")
    if not isinstance(claim, str) or not claim:
        return []
    if not isinstance(sentences, list):
        return []

    spans: list[EvidenceSpan] = []
    seen_sentences: set[str] = set()
    for sentence in sentences:
        if not isinstance(sentence, str) or not sentence.strip():
            continue
        # The offline merge can keep the same sentence twice (one per extractor).
        if sentence in seen_sentences:
            continue
        seen_sentences.add(sentence)

        start: int | None = sentence.casefold().find(claim.casefold())
        end: int | None = None
        if start == -1:
            start = None
        else:
            end = start + len(claim)
        spans.append(EvidenceSpan(claim=claim, paper_id=paper_id, sentence=sentence, start=start, end=end))
    return spans


def build_citations(facts: list[GraphFact]) -> list[Citation]:
    by_paper: dict[str, dict[str, Any]] = {}
    for fact in facts:
        sources = []
        if isinstance(fact.value, dict):
            value_sources = fact.value.get("sources", [])
            if isinstance(value_sources, list):
                sources = value_sources
        for source in sources:
            if not isinstance(source, dict):
                continue
            paper_id = source.get("paper_id")
            title = source.get("title")
            url = source.get("url")
            if not all(isinstance(item, str) and item for item in (paper_id, title, url)):
                continue
            current = by_paper.setdefault(
                paper_id,
                {"title": title, "url": url, "claim_ids": [], "evidence": []},
            )
            current["claim_ids"].append(fact.fact_id)
            current["evidence"].extend(_evidence_spans(fact, paper_id))

        if fact.source_url and fact.paper_ids:
            paper_id = fact.paper_ids[0]
            title = fact.title or paper_id
            current = by_paper.setdefault(
                paper_id,
                {"title": title, "url": fact.source_url, "claim_ids": [], "evidence": []},
            )
            current["claim_ids"].append(fact.fact_id)

    citations: list[Citation] = []
    for paper_id, data in sorted(by_paper.items()):
        # The same fact can arrive twice (repeated rows); keep one span per claim + sentence.
        unique_evidence: list[EvidenceSpan] = []
        seen_keys: set[tuple[str, str]] = set()
        for span in data["evidence"]:
            key = (span.claim, span.sentence)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            unique_evidence.append(span)
        data["evidence"] = unique_evidence

        try:
            citations.append(
                Citation(
                    paper_id=paper_id,
                    title=data["title"],
                    url=data["url"],
                    claim_ids=sorted(set(data["claim_ids"])),
                    evidence=data["evidence"],
                )
            )
        except ValidationError:
            continue
    return citations


def build_answer_graph(
    facts: list[GraphFact], linked_entities: list[LinkedEntity], citations: list[Citation],
    max_edges: int = 80,
) -> AnswerGraph:
    """A bounded view of the actual facts returned for this turn, never inferred from answer text."""
    names = {entity.id: entity.name for entity in linked_entities}
    labels = {entity.id: entity.label for entity in linked_entities}
    for citation in citations:
        names[citation.paper_id] = citation.title
        labels[citation.paper_id] = "Paper"

    nodes: dict[str, AnswerGraphNode] = {}
    edges: list[AnswerGraphEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()
    truncated = False

    def add_node(node_id: str, name: str | None = None) -> None:
        if node_id in nodes:
            return
        if len(nodes) >= max_edges * 2 + 1:
            return
        node_name = names.get(node_id) or name or node_id
        kind = labels.get(node_id, "Entity")
        if node_id.startswith("paper:") or node_id.startswith("oa:W"):
            kind = "Paper"
        elif node_id.startswith("author:") or node_id.startswith("oa:A"):
            kind = "Author"
        nodes[node_id] = AnswerGraphNode(id=node_id, name=node_name, label=kind)

    for fact in facts:
        value = fact.value if isinstance(fact.value, dict) else {}
        target_name = value.get("name") if isinstance(value.get("name"), str) else None
        if fact.title and fact.subject_id in fact.paper_ids:
            names.setdefault(fact.subject_id, fact.title)
            labels.setdefault(fact.subject_id, "Paper")

        # Search matches and rankings are retrieval/aggregate results, not graph edges.
        if fact.predicate == "SEMANTIC_MATCH" or fact.predicate.startswith("RANKED_"):
            if fact.object_id:
                add_node(fact.object_id, target_name)
            continue
        if fact.predicate == "PAPER_ABSTRACT":
            add_node(fact.subject_id, fact.title)
            continue
        if fact.predicate == "COAUTHOR_PATH":
            ids = value.get("author_ids")
            path_names = value.get("author_names")
            if isinstance(ids, list) and len(ids) >= 2 and all(isinstance(item, str) for item in ids):
                for index, node_id in enumerate(ids):
                    name = None
                    if (
                        isinstance(path_names, list)
                        and index < len(path_names)
                        and isinstance(path_names[index], str)
                    ):
                        name = path_names[index]
                    add_node(node_id, name)
                for source, target in zip(ids, ids[1:], strict=False):
                    key = (source, target, "COAUTHORED_WITH")
                    if key not in seen_edges and len(edges) < max_edges:
                        edges.append(AnswerGraphEdge(
                            id=f"{fact.fact_id}:{len(edges)}", source=source, target=target,
                            predicate="COAUTHORED_WITH",
                        ))
                        seen_edges.add(key)
                if len(ids) - 1 > max_edges:
                    truncated = True
                continue

        if not fact.object_id:
            continue
        if len(edges) >= max_edges:
            truncated = True
            break
        add_node(fact.subject_id)
        add_node(fact.object_id, None if fact.predicate == "SHARED_PAPER_WITH" else target_name)
        key = (fact.subject_id, fact.object_id, fact.predicate)
        if key in seen_edges:
            continue
        edges.append(AnswerGraphEdge(
            id=fact.fact_id, source=fact.subject_id, target=fact.object_id,
            predicate=fact.predicate, paper_ids=fact.paper_ids[:10],
        ))
        seen_edges.add(key)

    return AnswerGraph(nodes=list(nodes.values()), edges=edges, truncated=truncated)
