"""Build the 30-question human-like evaluation set from the live read-only graph.

The wording is manually curated, while expected facts and citations are fetched from Neo4j.
The resulting labels are silver/source-validated, never human or independent gold.
"""

# ruff: noqa: E402 -- executable scripts add the repository root before local imports.

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.generate_from_graph import build_repository
from datasets.io import write_models
from datasets.schema import (
    EntityMention,
    ExpectedCitations,
    ExpectedFacts,
    ExpectedQuery,
    QuestionCase,
    ReviewStatus,
)
from graphrag.evidence import EvidenceNormalizer, build_citations
from graphrag.models import GraphFact, QueryAction, QueryStep

SEED = 20261130
SNAPSHOT_VERSION = (
    "processed-manifest-sha256:c2c3f94e79086dc28592bc2188c3e023f2bd7bf062a75a977f9029ba824732f1"
)
DEFAULT_FILTERS = {
    "year_from": None,
    "year_to": None,
    "topic_id": None,
    "citation_direction": "both",
}


@dataclass(frozen=True)
class PlannedAction:
    action: QueryAction
    params: dict[str, Any]


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    question: str
    interaction_class: str
    hop_type: str | None
    actions: tuple[PlannedAction, ...] = ()
    mentions: tuple[EntityMention, ...] = ()


def _unique_entity(catalog, label: str, name: str):
    matches = [entity for entity in catalog if entity.label == label and entity.name == name]
    if len(matches) != 1:
        raise ValueError(f"expected one {label} named {name!r}, found {len(matches)}")
    return matches[0]


def _build_specs(catalog) -> list[CaseSpec]:
    def author(name: str):
        return _unique_entity(catalog, "Author", name)

    def paper(title: str):
        return _unique_entity(catalog, "Paper", title)

    def topic(name: str):
        return _unique_entity(catalog, "Topic", name)

    def mention(entity) -> EntityMention:
        return EntityMention(text=entity.name, type=entity.label)

    maosong = author("Maosong Sun")
    xipeng = author("Xipeng Qiu")
    furu = author("Furu Wei")
    tao = author("Tao Gui")
    diyi = author("Diyi Yang")
    collie = paper("CoLLiE: Collaborative Training of Large Language Models in an Efficient Way")
    alignbench = paper("AlignBench: Benchmarking Chinese Alignment of Large Language Models")
    cold_fusion = paper("ColD Fusion: Collaborative Descent for Distributed Multitask Finetuning")
    pitfalls = paper("Pitfalls of Evaluating Language Models with Open Benchmarks")
    retrieval = topic("Retrieval and RAG")

    specs = [
        CaseSpec("humanlike-001", "Xin chào, hôm nay bạn thế nào?", "normal", None),
        CaseSpec(
            "humanlike-002",
            "Cảm ơn nhé, bạn có thể giúp mình một chút được không?",
            "normal",
            None,
        ),
        CaseSpec(
            "humanlike-003",
            "Trước khi bắt đầu, bạn giới thiệu ngắn gọn về mình được chứ?",
            "normal",
            None,
        ),
        CaseSpec(
            "humanlike-004",
            "Bạn hiểu gì về AI cho y tế? Mình muốn nghe một bức tranh tổng quan.",
            "out_of_scope",
            None,
        ),
        CaseSpec("humanlike-005", "Ngày mai Hà Nội có mưa không nhỉ?", "out_of_scope", None),
        CaseSpec(
            "humanlike-006",
            "Mình có ba ngày ở Đà Nẵng, bạn gợi ý lịch trình giúp mình nhé?",
            "out_of_scope",
            None,
        ),
        CaseSpec(
            "humanlike-007",
            "Maosong Sun đã công bố những bài báo nào trong corpus này?",
            "in_scope",
            "single_hop",
            (PlannedAction(QueryAction.AUTHOR_PAPERS, {"author_id": maosong.id}),),
            (mention(maosong),),
        ),
        CaseSpec(
            "humanlike-008",
            "Trong tập dữ liệu này, Xipeng Qiu từng viết bài cùng những ai?",
            "in_scope",
            "single_hop",
            (PlannedAction(QueryAction.COAUTHORS, {"author_id": xipeng.id}),),
            (mention(xipeng),),
        ),
        CaseSpec(
            "humanlike-009",
            f"Bài “{collie.name}” do những ai viết vậy?",
            "in_scope",
            "single_hop",
            (PlannedAction(QueryAction.PAPER_AUTHORS, {"paper_id": collie.id}),),
            (mention(collie),),
        ),
        CaseSpec(
            "humanlike-010",
            f"Mình muốn biết bài “{alignbench.name}” được đăng ở hội nghị nào.",
            "in_scope",
            "single_hop",
            (PlannedAction(QueryAction.PAPER_VENUE, {"paper_id": alignbench.id}),),
            (mention(alignbench),),
        ),
        CaseSpec(
            "humanlike-011",
            f"Trong corpus, có bài nào trích dẫn hoặc được trích dẫn bởi “{cold_fusion.name}” không?",
            "in_scope",
            "single_hop",
            (
                PlannedAction(
                    QueryAction.PAPER_CITATIONS,
                    {"paper_id": cold_fusion.id, "direction": "both"},
                ),
            ),
            (mention(cold_fusion),),
        ),
        CaseSpec(
            "humanlike-012",
            "Bạn tìm giúp mình các bài thuộc chủ đề Retrieval and RAG nhé.",
            "in_scope",
            "single_hop",
            (PlannedAction(QueryAction.TOPIC_PAPERS, {"topic_id": retrieval.id}),),
            (mention(retrieval),),
        ),
        CaseSpec(
            "humanlike-013",
            f"Bài “{pitfalls.name}” có nhắc đến những phương pháp nào?",
            "in_scope",
            "single_hop",
            (PlannedAction(QueryAction.PAPER_METHODS, {"paper_id": pitfalls.id}),),
            (mention(pitfalls),),
        ),
        CaseSpec(
            "humanlike-014",
            f"Những bộ dữ liệu nào được dùng để đánh giá trong bài “{pitfalls.name}”?",
            "in_scope",
            "single_hop",
            (PlannedAction(QueryAction.PAPER_DATASETS, {"paper_id": pitfalls.id}),),
            (mention(pitfalls),),
        ),
    ]

    explicit_pairs = [
        (
            "Xipeng Qiu",
            "Tao Gui",
            "Xipeng Qiu và Tao Gui có mối liên hệ gián tiếp nào qua mạng đồng tác giả không?",
        ),
        (
            "Maosong Sun",
            "Damai Dai",
            "Nếu lần theo các bài viết chung, Maosong Sun liên hệ với Damai Dai qua ai?",
        ),
        (
            "Furu Wei",
            "Yuxiao Dong",
            "Furu Wei và Yuxiao Dong được nối với nhau qua cộng sự nào trong corpus?",
        ),
        (
            "Ji-Rong Wen",
            "Minlie Huang",
            "Mối liên hệ nghiên cứu gián tiếp giữa Ji-Rong Wen và Minlie Huang đi qua ai?",
        ),
        ("Diyi Yang", "Mor Geva", "Diyi Yang và Mor Geva có chung một cầu nối đồng tác giả nào không?"),
        ("Nanyun Peng", "Yejin Choi", "Nanyun Peng liên hệ với Yejin Choi qua người cộng tác nào?"),
        (
            "Dacheng Tao",
            "Zhiliang Tian",
            "Trong mạng đồng tác giả, ai là người nối Dacheng Tao với Zhiliang Tian?",
        ),
        (
            "Yuxiao Dong",
            "Zhiliang Tian",
            "Yuxiao Dong và Zhiliang Tian được kết nối gián tiếp qua tác giả nào?",
        ),
    ]
    for index, (left_name, right_name, question) in enumerate(explicit_pairs, start=15):
        left, right = author(left_name), author(right_name)
        specs.append(
            CaseSpec(
                f"humanlike-{index:03d}",
                question,
                "in_scope",
                "explicit_multi_hop",
                (
                    PlannedAction(
                        QueryAction.AUTHOR_PATH,
                        {"author_id": left.id, "other_author_id": right.id},
                    ),
                ),
                (mention(left), mention(right)),
            )
        )

    implicit_specs = [
        (
            xipeng,
            "Những người từng viết bài cùng Xipeng Qiu thuộc các trường đại học hoặc tổ chức nào?",
            (PlannedAction(QueryAction.COAUTHOR_AFFILIATIONS, {"author_id": xipeng.id}),),
        ),
        (
            maosong,
            "Các cộng sự của Maosong Sun khai báo cơ quan nào trên chính những bài họ viết chung?",
            (PlannedAction(QueryAction.COAUTHOR_AFFILIATIONS, {"author_id": maosong.id}),),
        ),
        (
            furu,
            "Cho mình biết cơ quan của các đồng tác giả từng làm việc cùng Furu Wei trong corpus.",
            (PlannedAction(QueryAction.COAUTHOR_AFFILIATIONS, {"author_id": furu.id}),),
        ),
        (
            tao,
            "Tao Gui từng cộng tác với những người thuộc tổ chức nào?",
            (PlannedAction(QueryAction.COAUTHOR_AFFILIATIONS, {"author_id": tao.id}),),
        ),
        (
            xipeng,
            "Cho mình xem các bài của Xipeng Qiu, kèm cơ quan được ghi nhận theo từng bài.",
            (
                PlannedAction(QueryAction.AUTHOR_PAPERS, {"author_id": xipeng.id}),
                PlannedAction(QueryAction.AUTHOR_AFFILIATIONS, {"author_id": xipeng.id}),
            ),
        ),
        (
            furu,
            "Mình muốn xem hồ sơ công bố của Furu Wei: có những bài nào và mỗi bài gắn với cơ quan nào?",
            (
                PlannedAction(QueryAction.AUTHOR_PAPERS, {"author_id": furu.id}),
                PlannedAction(QueryAction.AUTHOR_AFFILIATIONS, {"author_id": furu.id}),
            ),
        ),
        (
            maosong,
            "Maosong Sun có các công trình nào trong tập dữ liệu, và thông tin cơ quan đi kèm là gì?",
            (
                PlannedAction(QueryAction.AUTHOR_PAPERS, {"author_id": maosong.id}),
                PlannedAction(QueryAction.AUTHOR_AFFILIATIONS, {"author_id": maosong.id}),
            ),
        ),
        (
            diyi,
            "Bạn tổng hợp giúp các bài của Diyi Yang cùng tổ chức được ghi trên từng bài nhé.",
            (
                PlannedAction(QueryAction.AUTHOR_PAPERS, {"author_id": diyi.id}),
                PlannedAction(QueryAction.AUTHOR_AFFILIATIONS, {"author_id": diyi.id}),
            ),
        ),
    ]
    for index, (entity, question, actions) in enumerate(implicit_specs, start=23):
        specs.append(
            CaseSpec(
                f"humanlike-{index:03d}",
                question,
                "in_scope",
                "implicit_multi_hop",
                actions,
                (mention(entity),),
            )
        )
    return specs


def _answer_from_facts(facts: list[GraphFact]) -> str:
    values: list[str] = []
    seen: set[str] = set()
    for fact in facts:
        value = fact.value if isinstance(fact.value, dict) else {}
        if fact.predicate == "COAUTHOR_PATH" and isinstance(value.get("author_names"), list):
            candidates = [str(name) for name in value["author_names"]]
        else:
            candidate = value.get("name") or fact.object_id
            candidates = [str(candidate)] if candidate else []
        for candidate in candidates:
            if candidate not in seen:
                seen.add(candidate)
                values.append(candidate)
    return "; ".join(values)


async def build_cases(execute: bool) -> list[QuestionCase]:
    if not execute:
        raise ValueError("live Neo4j reads require --execute")
    repository = await build_repository("neo4j")
    normalizer = EvidenceNormalizer()
    try:
        catalog = await repository.entity_catalog(force_refresh=True)
        specs = _build_specs(catalog)
        cases: list[QuestionCase] = []
        for spec in specs:
            facts_by_claim: dict[str, GraphFact] = {}
            fingerprints: list[str] = []
            truncated = False
            record_count = 0
            for planned in spec.actions:
                params = {
                    **planned.params,
                    "year_from": planned.params.get("year_from"),
                    "year_to": planned.params.get("year_to"),
                }
                if planned.action == QueryAction.PAPER_CITATIONS:
                    params["direction"] = planned.params.get("direction", "both")
                step = QueryStep(action=planned.action, params=params, expected_fields=[], limit=100)
                result = await repository.execute(step)
                record_count += len(result.records)
                truncated = truncated or result.truncated
                fingerprints.append(step.fingerprint)
                for fact in normalizer.normalize(result.records):
                    facts_by_claim[fact.fact_id] = fact
            facts = list(facts_by_claim.values())
            citations = build_citations(facts)
            first_action = spec.actions[0] if spec.actions else None
            entity_ids = list(
                dict.fromkeys(
                    str(value)
                    for action in spec.actions
                    for key, value in action.params.items()
                    if key.endswith("_id")
                )
            )
            expected_route = "graph_qa" if first_action else "out_of_scope"
            expected_status = (
                ("partial" if truncated else "answered" if facts else "not_found")
                if first_action
                else "out_of_scope"
            )
            cases.append(
                QuestionCase(
                    case_id=spec.case_id,
                    question=spec.question,
                    expected_route=expected_route,
                    expected_status=expected_status,
                    expected_query=ExpectedQuery(
                        intent=first_action.action.value if first_action else "unknown",
                        entity_ids=entity_ids,
                        params=first_action.params if first_action else {},
                    ),
                    expected_facts=ExpectedFacts(
                        predicates=[fact.predicate for fact in facts],
                        object_ids=[fact.object_id for fact in facts if fact.object_id],
                        answer=_answer_from_facts(facts),
                    ),
                    expected_citations=ExpectedCitations(
                        paper_ids=[citation.paper_id for citation in citations],
                        source_urls=[citation.url for citation in citations],
                    ),
                    entity_mentions=list(spec.mentions),
                    filters=dict(DEFAULT_FILTERS),
                    verified_facts=[fact.model_dump(mode="json") for fact in facts],
                    scope_id="nlpgraph-v1",
                    snapshot_version=SNAPSHOT_VERSION,
                    template_id=f"humanlike.{spec.hop_type or spec.interaction_class}.v1",
                    group_id="|".join(sorted(entity_ids)) or spec.case_id,
                    seed=SEED,
                    review_status=ReviewStatus.SILVER_APPROVED,
                    reviewer_note="silver_auto:live_neo4j_exact_query_20261130",
                    split="test",
                    provenance={
                        "provider": "neo4j",
                        "records": record_count,
                        "truncated": truncated,
                        "query_fingerprints": fingerprints,
                        "validation_level": "live_readonly_exact_query",
                        "question_authoring": "manually_curated_humanlike_surface",
                        "interaction_class": spec.interaction_class,
                        "hop_type": spec.hop_type,
                        "label_boundary": "source_validated_silver_not_human_gold",
                    },
                )
            )
        return cases
    finally:
        await repository.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("data/splits/humanlike_hop_eval_v1.jsonl"))
    parser.add_argument("--queries", type=Path, default=Path("query.txt"))
    args = parser.parse_args()
    cases = asyncio.run(build_cases(args.execute))
    if len(cases) != 30:
        raise ValueError(f"expected exactly 30 cases, found {len(cases)}")
    write_models(args.out, cases)
    args.queries.write_text(
        "".join(f"{index:02d}. {case.question}\n" for index, case in enumerate(cases, start=1)),
        encoding="utf-8",
    )
    print(f"wrote {len(cases)} live source-validated cases to {args.out} and {args.queries}")


if __name__ == "__main__":
    main()
