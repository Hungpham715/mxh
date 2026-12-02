"""Build the human-like evaluation set from the live read-only graph (--per-hop, default 50).

Composition (N = --per-hop; 6 + 3N cases total):
- 3 normal + 3 out-of-scope conversation questions.
- N single-hop questions spread across the catalog intents (papers, coauthors, venues,
  citations, topics, affiliations, shared papers, enrichment relations, two count questions).
- N explicit multi-hop questions: two named authors whose verified shortest coauthor path
  has hop_count >= 2 (direct coauthor pairs are single-hop and are excluded).
- N implicit multi-hop questions: the intermediate entity is never named (coauthor
  affiliations, and publication profile = papers + per-paper affiliations).

Example (100 per hop, 306 cases):
  uv run python scripts/build_humanlike_hop_dataset_v2.py --execute --per-hop 100 \
      --case-prefix humanlike-v3 --out data/splits/humanlike_hop_eval_v3.jsonl

Question wording is manually curated natural Vietnamese; questions never refer to "the
database/corpus" (a banned-phrases guard enforces this). Expected facts and citations are
fetched from Neo4j through the read-only catalog, so labels are silver/source-validated,
never human or independent gold.

Selection is deterministic (fixed seed) and uses only catalog queries: candidate authors come
from NETWORK_TOP plus a seeded catalog sample; multi-hop pairs come from a coauthor adjacency
built with COAUTHORS and are then verified with AUTHOR_PATH.
"""

# ruff: noqa: E402 -- executable scripts add the repository root before local imports.

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from dataclasses import dataclass, replace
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
from graphrag.answer import GroundedAnswerGenerator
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
BANNED_QUESTION_PHRASES = (
    "corpus",
    "tập dữ liệu",
    "cơ sở dữ liệu",
    "dữ liệu của bạn",
    "trong db",
    "db này",
    "hệ thống của bạn",
    "kho dữ liệu",
)

# Manually curated natural Vietnamese surfaces, rotated per intent. Placeholders: {a} author,
# {b} second author, {p} paper title, {t} topic/task, {m} method, {d} dataset.
SURFACES: dict[str, list[str]] = {
    "author_papers": [
        "{a} đã công bố những bài báo nào?",
        "Cho mình xem các bài báo của {a} với.",
        "{a} có những công trình nào?",
        "Mình muốn biết {a} đã viết những bài gì.",
        "Liệt kê giúp mình các bài báo của {a} nhé.",
        "Các bài báo của {a} gồm những bài nào?",
        "Mình đang tìm hiểu về {a}, cho mình xem các bài đã công bố nhé.",
        "{a} đứng tên những bài báo nào?",
        "Các công bố của {a} gồm những gì?",
        "Cho mình danh sách bài báo của {a}.",
        "Mình muốn đọc các bài của {a}, liệt kê giúp mình với.",
        "Những bài báo nào gắn với tên tuổi {a}?",
    ],
    "author_papers_count": [
        "{a} có bao nhiêu bài báo?",
        "{a} đã công bố bao nhiêu bài?",
    ],
    "coauthors": [
        "{a} từng viết bài cùng những ai?",
        "Những ai là đồng tác giả của {a}?",
        "Cho mình biết các cộng sự đã viết bài cùng {a}.",
        "{a} đã cộng tác với những ai?",
        "Danh sách đồng tác giả của {a} gồm những ai?",
        "Ai từng cùng đứng tên bài báo với {a}?",
        "Mình tò mò không biết {a} hay viết chung với ai.",
        "Những người từng cộng tác với {a} gồm ai?",
        "Cho mình xem các đồng tác giả của {a}.",
        "Ai là những người viết chung bài với {a}?",
        "{a} có những cộng sự nghiên cứu nào?",
        "Kể mình nghe các đồng tác giả của {a} đi.",
    ],
    "coauthors_count": ["{a} có bao nhiêu đồng tác giả?"],
    "paper_authors": [
        "Bài “{p}” do những ai viết vậy?",
        "Ai là tác giả của bài “{p}”?",
        "Cho mình biết nhóm tác giả của bài “{p}”.",
        "Bài “{p}” được viết bởi những ai?",
        "Những ai đứng tên bài “{p}”?",
        "Mình muốn biết tác giả của bài “{p}”.",
        "Ai viết bài “{p}” vậy?",
        "Bài “{p}” là công trình của những ai?",
        "Cho mình biết ai đứng tên bài “{p}”.",
        "Nhóm nghiên cứu nào đứng sau bài “{p}”?",
    ],
    "paper_venue": [
        "Bài “{p}” được đăng ở hội nghị nào?",
        "Mình muốn biết bài “{p}” xuất hiện ở venue nào.",
        "Bài “{p}” được công bố ở đâu vậy?",
        "Cho mình biết venue của bài “{p}”.",
        "Bài “{p}” đăng ở đâu?",
        "Hội nghị hay tạp chí nào đăng bài “{p}”?",
        "Mình muốn biết nơi công bố của bài “{p}”.",
        "Bài “{p}” xuất hiện trong proceedings nào?",
    ],
    "paper_citations": [
        "Có bài nào trích dẫn hoặc được trích dẫn bởi “{p}” không?",
        "Bài “{p}” có liên quan trích dẫn với những bài nào?",
        "Mình muốn xem các trích dẫn của bài “{p}”.",
        "Những bài nào có trích dẫn qua lại với “{p}”?",
        "Bài “{p}” trích dẫn những ai và được ai trích dẫn?",
        "Có liên hệ trích dẫn nào quanh bài “{p}” không?",
        "Cho mình xem các trích dẫn liên quan tới bài “{p}”.",
        "Bài “{p}” nối với bài nào qua trích dẫn?",
    ],
    "topic_papers": [
        "Bạn tìm giúp mình các bài thuộc chủ đề {t} nhé.",
        "Chủ đề {t} có những bài báo nào?",
        "Cho mình xem các bài về {t}.",
        "Những bài nào được gắn chủ đề {t}?",
        "Mình quan tâm chủ đề {t}, có bài nào không?",
        "Các bài thuộc chủ đề {t} gồm những bài nào?",
        "Cho mình danh sách bài về chủ đề {t}.",
        "Chủ đề {t} hiện có những công trình nào?",
    ],
    "author_affiliations": [
        "{a} làm việc ở cơ quan nào theo các bài báo?",
        "Cơ quan của {a} được ghi nhận là gì?",
        "Cho mình biết trường/viện của {a} qua các công bố.",
        "{a} thuộc tổ chức nào trong các bài đã viết?",
        "{a} công tác ở đâu theo các công bố?",
        "Mình muốn biết cơ quan của {a}.",
        "Các bài của {a} ghi nhận tác giả này thuộc viện/trường nào?",
        "{a} gắn với tổ chức nào trong nghiên cứu?",
    ],
    "shared_papers": [
        "{a} và {b} có bài báo chung nào?",
        "Những bài nào được viết bởi cả {a} và {b}?",
        "Cho mình xem các công trình chung của {a} và {b}.",
        "{a} với {b} từng cùng đứng tên bài nào?",
        "{a} với {b} có công trình chung nào không?",
        "Kể mình nghe các bài mà cả {a} và {b} cùng viết.",
        "Hai người {a} và {b} từng hợp tác trong bài nào?",
        "Cho mình xem bằng chứng hợp tác giữa {a} và {b}.",
    ],
    "paper_methods": [
        "Bài “{p}” có nhắc đến những phương pháp nào?",
        "Những phương pháp nào được dùng trong bài “{p}”?",
        "Cho mình biết các phương pháp của bài “{p}”.",
        "Bài “{p}” dùng những phương pháp gì?",
        "Các kỹ thuật trong bài “{p}” là gì?",
        "Mình muốn biết phương pháp của bài “{p}”.",
    ],
    "paper_datasets": [
        "Những bộ dữ liệu nào được dùng để đánh giá trong bài “{p}”?",
        "Bài “{p}” được đánh giá trên bộ dữ liệu nào?",
        "Cho mình biết các bộ dữ liệu của bài “{p}”.",
        "Bài “{p}” thử nghiệm trên dữ liệu nào?",
        "Dữ liệu đánh giá của bài “{p}” gồm những bộ nào?",
        "Cho mình biết benchmark của bài “{p}”.",
    ],
    "paper_tasks": [
        "Bài “{p}” giải quyết bài toán nào?",
        "Những bài toán nào được đặt ra trong bài “{p}”?",
        "Cho mình biết bài toán nghiên cứu của bài “{p}”.",
        "Bài “{p}” nhắm tới bài toán gì?",
        "Mục tiêu nghiên cứu của bài “{p}” là bài toán nào?",
        "Bài “{p}” tập trung giải quyết vấn đề gì?",
    ],
    "method_papers": [
        "Những bài nào sử dụng phương pháp {m}?",
        "Cho mình xem các bài dùng {m}.",
    ],
    "dataset_papers": [
        "Những bài nào được đánh giá trên {d}?",
        "Các bài dùng bộ dữ liệu {d} gồm bài nào?",
    ],
    "task_papers": [
        "Những bài nào giải quyết bài toán {t}?",
        "Cho mình xem các bài về bài toán {t}.",
    ],
    "author_path": [
        "{a} và {b} có mối liên hệ gián tiếp nào qua mạng đồng tác giả không?",
        "Nếu lần theo các bài viết chung, {a} liên hệ với {b} qua ai?",
        "{a} và {b} được nối với nhau qua cộng sự nào?",
        "Mối liên hệ nghiên cứu gián tiếp giữa {a} và {b} đi qua ai?",
        "{a} và {b} có chung một cầu nối đồng tác giả nào không?",
        "{a} liên hệ với {b} qua người cộng tác nào?",
        "Trong mạng đồng tác giả, ai là người nối {a} với {b}?",
        "{a} và {b} được kết nối gián tiếp qua tác giả nào?",
        "Giữa {a} và {b} có sợi dây liên hệ nào qua cộng sự không?",
        "{a} với {b} đi qua ai trong mạng đồng tác giả?",
        "Mình muốn biết cầu nối nghiên cứu giữa {a} và {b}.",
        "Ai là mắt xích nối {a} với {b} trong nghiên cứu?",
    ],
    "coauthor_affiliations": [
        "Những người từng viết bài cùng {a} thuộc các trường đại học hoặc tổ chức nào?",
        "Các cộng sự của {a} khai báo cơ quan nào trên chính những bài họ viết chung?",
        "Cho mình biết cơ quan của các đồng tác giả từng làm việc cùng {a}.",
        "{a} từng cộng tác với những người thuộc tổ chức nào?",
        "Đồng tác giả của {a} đến từ những cơ quan nào?",
        "Những người viết chung bài với {a} thuộc viện/trường nào?",
        "Mình muốn biết đồng tác giả của {a} thuộc những cơ quan nào.",
        "Các cộng sự của {a} xuất thân từ trường/viện nào?",
        "Những người cộng tác với {a} thuộc tổ chức gì?",
        "Cho mình xem cơ quan của những người viết chung với {a}.",
    ],
    "author_profile": [
        "Cho mình xem các bài của {a}, kèm cơ quan được ghi nhận theo từng bài.",
        "Mình muốn xem hồ sơ công bố của {a}: có những bài nào và mỗi bài gắn với cơ quan nào?",
        "{a} có các công trình nào, và thông tin cơ quan đi kèm là gì?",
        "Bạn tổng hợp giúp các bài của {a} cùng tổ chức được ghi trên từng bài nhé.",
        "Hồ sơ nghiên cứu của {a} gồm những bài nào và cơ quan nào?",
        "Tổng hợp giúp mình công bố của {a} kèm cơ quan trên từng bài.",
        "Mình muốn hồ sơ công bố của {a}: bài nào, cơ quan nào.",
        "Cho mình cái nhìn tổng quan về công bố của {a} kèm cơ quan.",
        "Liệt kê bài của {a} và cho biết mỗi bài ghi nhận cơ quan nào.",
        "Tóm tắt giúp mình các công bố của {a} qua từng bài và cơ quan.",
    ],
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
    is_count: bool = False


def _surface(intent_key: str, index: int, **names: str) -> str:
    templates = SURFACES[intent_key]
    return templates[index % len(templates)].format(**names)


def _check_question(question: str) -> None:
    normalized = question.casefold()
    for phrase in BANNED_QUESTION_PHRASES:
        if phrase in normalized:
            raise ValueError(f"question contains banned machine-like phrase {phrase!r}: {question}")


async def _run(repository, action: QueryAction, params: dict[str, Any]):
    full_params = {
        **params,
        "year_from": params.get("year_from"),
        "year_to": params.get("year_to"),
    }
    if action == QueryAction.PAPER_CITATIONS:
        full_params["direction"] = params.get("direction", "both")
    step = QueryStep(action=action, params=full_params, expected_fields=[], limit=100)
    return await repository.execute(step)


def _unique_name_entities(catalog, label: str) -> list:
    """Entities of one label whose display name is unique in the catalog (linkable unambiguously)."""
    names: dict[str, int] = {}
    for entity in catalog:
        if entity.label == label:
            names[entity.name] = names.get(entity.name, 0) + 1
    return [entity for entity in catalog if entity.label == label and names[entity.name] == 1]


def _mention(entity) -> EntityMention:
    return EntityMention(text=entity.name, type=entity.label)


def _citation_paper_ids_from_analysis() -> list[str]:
    """Paper ids touching a CITES edge, from the offline citation analysis (selection hint only)."""
    analysis_path = ROOT.parent / "offline" / "output" / "analysis" / "paper_citation_network.json"
    if not analysis_path.exists():
        return []
    data = json.loads(analysis_path.read_text(encoding="utf-8"))
    ids: list[str] = []
    seen: set[str] = set()
    for edge in data.get("edges", []):
        for key in ("source", "target"):
            paper_id = edge.get(key)
            if paper_id and paper_id not in seen:
                seen.add(paper_id)
                ids.append(paper_id)
    return ids


class Selector:
    """Deterministic candidate selection using only read-only catalog queries."""

    def __init__(self, repository, catalog, rng: random.Random) -> None:
        self.repository = repository
        self.catalog = catalog
        self.rng = rng
        self.authors = _unique_name_entities(catalog, "Author")
        self.papers = _unique_name_entities(catalog, "Paper")
        self.author_by_id = {entity.id: entity for entity in self.authors}
        self._probe_cache: dict[tuple, Any] = {}
        self.probe_count = 0

    async def probe(self, action: QueryAction, params: dict[str, Any]):
        key = (action, tuple(sorted((k, str(v)) for k, v in params.items())))
        if key not in self._probe_cache:
            self._probe_cache[key] = await _run(self.repository, action, params)
            self.probe_count += 1
            if self.probe_count % 50 == 0:
                print(f"selection probes: {self.probe_count}", flush=True)
        return self._probe_cache[key]

    async def ranked_authors(self) -> list:
        result = await self.probe(QueryAction.NETWORK_TOP, {})
        ranked = []
        for record in result.records:
            entity = self.author_by_id.get(record["object_id"])
            if entity is not None:
                ranked.append(entity)
        return ranked

    def candidate_authors(self, ranked: list, per_hop: int = 50) -> list:
        """Ranked authors first (rich neighborhoods), then a seeded sample for diversity."""
        rest = [entity for entity in self.authors if entity not in ranked]
        self.rng.shuffle(rest)
        return ranked + rest[: 6 * per_hop]

    def candidate_papers(self) -> list:
        papers = list(self.papers)
        self.rng.shuffle(papers)
        return papers


def _single_hop_quotas(per_hop: int) -> dict[str, int]:
    """Intent quotas scaled from the 50-case base; topics are capped by the 6 catalog topics."""
    scale = per_hop / 50
    quotas = {
        "author_papers": round(6 * scale),
        "coauthors": round(6 * scale),
        "paper_authors": round(6 * scale),
        "paper_venue": round(4 * scale),
        "paper_citations": round(4 * scale),
        "topic_papers": min(6, round(4 * scale)),
        "author_affiliations": round(4 * scale),
        "shared_papers": round(4 * scale),
        "paper_methods": round(3 * scale),
        "paper_datasets": round(3 * scale),
        "paper_tasks": round(3 * scale),
        "method_papers": round(1 * scale),
        "dataset_papers": round(1 * scale),
        "task_papers": round(1 * scale),
    }
    # Absorb rounding (and the topic cap) into the largest author-centric bucket.
    quotas["author_papers"] += per_hop - sum(quotas.values())
    return quotas


async def _select_single_hop(
    selector: Selector, candidates: list, start_index: int, per_hop: int, case_prefix: str
) -> list[CaseSpec]:
    quotas = _single_hop_quotas(per_hop)
    specs: list[CaseSpec] = []
    used_authors: set[str] = set()
    used_papers: set[str] = set()
    counters: dict[str, int] = {}

    def next_index(key: str) -> int:
        counters[key] = counters.get(key, 0) + 1
        return counters[key] - 1

    async def author_for(action: QueryAction) -> Any | None:
        for entity in candidates:
            if entity.id in used_authors:
                continue
            result = await selector.probe(action, {"author_id": entity.id})
            if not result.records or result.truncated:
                continue
            used_authors.add(entity.id)
            return entity
        return None

    # author_papers (last case is a count variant)
    for i in range(quotas["author_papers"]):
        entity = await author_for(QueryAction.AUTHOR_PAPERS)
        if entity is None:
            break
        is_count = i == quotas["author_papers"] - 1
        key = "author_papers_count" if is_count else "author_papers"
        specs.append(
            CaseSpec(
                "",
                _surface(key, next_index(key), a=entity.name),
                "in_scope",
                "single_hop",
                (PlannedAction(QueryAction.AUTHOR_PAPERS, {"author_id": entity.id}),),
                (_mention(entity),),
                is_count=is_count,
            )
        )

    # coauthors (last case is a count variant)
    coauthor_results: dict[str, Any] = {}
    for i in range(quotas["coauthors"]):
        entity = await author_for(QueryAction.COAUTHORS)
        if entity is None:
            break
        coauthor_results[entity.id] = await selector.probe(QueryAction.COAUTHORS, {"author_id": entity.id})
        is_count = i == quotas["coauthors"] - 1
        key = "coauthors_count" if is_count else "coauthors"
        specs.append(
            CaseSpec(
                "",
                _surface(key, next_index(key), a=entity.name),
                "in_scope",
                "single_hop",
                (PlannedAction(QueryAction.COAUTHORS, {"author_id": entity.id}),),
                (_mention(entity),),
                is_count=is_count,
            )
        )

    # paper-centric intents: walk the seeded paper list once, probing what is still needed.
    paper_quotas = {
        QueryAction.PAPER_CITATIONS: quotas["paper_citations"],
        QueryAction.PAPER_AUTHORS: quotas["paper_authors"],
        QueryAction.PAPER_VENUE: quotas["paper_venue"],
        QueryAction.PAPER_METHODS: quotas["paper_methods"],
        QueryAction.PAPER_DATASETS: quotas["paper_datasets"],
        QueryAction.PAPER_TASKS: quotas["paper_tasks"],
    }
    paper_found: dict[QueryAction, list] = {action: [] for action in paper_quotas}
    enrichment_entities: dict[str, dict[str, Any]] = {"Method": {}, "Dataset": {}, "Task": {}}
    # Citations are sparse (26 edges over 1,091 papers), so seed the walk with the papers the
    # offline citation analysis lists. This is only a selection hint; every label is still
    # fetched live through the catalog below.
    citation_paper_ids = _citation_paper_ids_from_analysis()
    paper_by_id = {paper.id: paper for paper in selector.papers}
    citation_candidates = [paper_by_id[pid] for pid in citation_paper_ids if pid in paper_by_id]
    walk_order = citation_candidates + [
        paper for paper in selector.candidate_papers() if paper.id not in set(citation_paper_ids)
    ]
    probes = 0
    for paper in walk_order:
        if all(len(paper_found[a]) >= n for a, n in paper_quotas.items()):
            break
        if probes >= 16 * per_hop:
            break
        probes += 1
        for action, quota in paper_quotas.items():
            if len(paper_found[action]) >= quota or paper.id in used_papers:
                continue
            params = {"paper_id": paper.id}
            if action == QueryAction.PAPER_CITATIONS:
                params["direction"] = "both"
            result = await selector.probe(action, params)
            if not result.records or result.truncated:
                continue
            paper_found[action].append(paper)
            used_papers.add(paper.id)
            if action in (QueryAction.PAPER_METHODS, QueryAction.PAPER_DATASETS, QueryAction.PAPER_TASKS):
                label = {
                    QueryAction.PAPER_METHODS: "Method",
                    QueryAction.PAPER_DATASETS: "Dataset",
                    QueryAction.PAPER_TASKS: "Task",
                }[action]
                for record in result.records:
                    value = record.get("value") or {}
                    if record.get("object_id") and value.get("name"):
                        enrichment_entities[label][record["object_id"]] = value["name"]
            break  # one intent per paper keeps the question set diverse

    intent_keys = {
        QueryAction.PAPER_AUTHORS: "paper_authors",
        QueryAction.PAPER_VENUE: "paper_venue",
        QueryAction.PAPER_CITATIONS: "paper_citations",
        QueryAction.PAPER_METHODS: "paper_methods",
        QueryAction.PAPER_DATASETS: "paper_datasets",
        QueryAction.PAPER_TASKS: "paper_tasks",
    }
    for action, papers in paper_found.items():
        for paper in papers:
            key = intent_keys[action]
            params = {"paper_id": paper.id}
            if action == QueryAction.PAPER_CITATIONS:
                params["direction"] = "both"
            specs.append(
                CaseSpec(
                    "",
                    _surface(key, next_index(key), p=paper.name),
                    "in_scope",
                    "single_hop",
                    (PlannedAction(action, params),),
                    (_mention(paper),),
                )
            )

    # topic_papers x4. Topics are few and large, so a truncated (>100 papers) result is kept:
    # the runtime page size is also 100, and both sides label the case "partial" honestly.
    topics = _unique_name_entities(selector.catalog, "Topic")
    selector.rng.shuffle(topics)
    topic_count = 0
    for topic in topics:
        if topic_count >= quotas["topic_papers"]:
            break
        result = await selector.probe(QueryAction.TOPIC_PAPERS, {"topic_id": topic.id})
        if not result.records:
            continue
        specs.append(
            CaseSpec(
                "",
                _surface("topic_papers", next_index("topic_papers"), t=topic.name),
                "in_scope",
                "single_hop",
                (PlannedAction(QueryAction.TOPIC_PAPERS, {"topic_id": topic.id}),),
                (_mention(topic),),
            )
        )
        topic_count += 1

    # author_affiliations
    for _ in range(quotas["author_affiliations"]):
        entity = await author_for(QueryAction.AUTHOR_AFFILIATIONS)
        if entity is None:
            break
        specs.append(
            CaseSpec(
                "",
                _surface("author_affiliations", next_index("author_affiliations"), a=entity.name),
                "in_scope",
                "single_hop",
                (PlannedAction(QueryAction.AUTHOR_AFFILIATIONS, {"author_id": entity.id}),),
                (_mention(entity),),
            )
        )

    # shared_papers x4: direct coauthor pairs taken from the coauthor results above.
    shared_count = 0
    for author_id, result in coauthor_results.items():
        if shared_count >= quotas["shared_papers"]:
            break
        author = selector.author_by_id[author_id]
        for record in result.records:
            other = selector.author_by_id.get(record["object_id"])
            if other is None:
                continue
            shared = await selector.probe(
                QueryAction.SHARED_PAPERS, {"author_id": author.id, "other_author_id": other.id}
            )
            if not shared.records or shared.truncated:
                continue
            specs.append(
                CaseSpec(
                    "",
                    _surface("shared_papers", next_index("shared_papers"), a=author.name, b=other.name),
                    "in_scope",
                    "single_hop",
                    (
                        PlannedAction(
                            QueryAction.SHARED_PAPERS,
                            {"author_id": author.id, "other_author_id": other.id},
                        ),
                    ),
                    (_mention(author), _mention(other)),
                )
            )
            shared_count += 1
            break

    # reverse enrichment intents, using entities discovered on the paper walk.
    reverse_intents = [
        ("Method", QueryAction.METHOD_PAPERS, "method_papers", "m"),
        ("Dataset", QueryAction.DATASET_PAPERS, "dataset_papers", "d"),
        ("Task", QueryAction.TASK_PAPERS, "task_papers", "t"),
    ]
    for label, action, key, placeholder in reverse_intents:
        found = 0
        for entity_id, name in enrichment_entities[label].items():
            if found >= quotas[key]:
                break
            params = {f"{label.casefold()}_id": entity_id}
            result = await selector.probe(action, params)
            if not result.records or result.truncated:
                continue
            specs.append(
                CaseSpec(
                    "",
                    _surface(key, next_index(key), **{placeholder: name}),
                    "in_scope",
                    "single_hop",
                    (PlannedAction(action, params),),
                    (EntityMention(text=name, type=label),),
                )
            )
            found += 1

    numbered: list[CaseSpec] = []
    for index, spec in enumerate(specs, start=start_index):
        numbered.append(replace(spec, case_id=f"{case_prefix}-{index:03d}"))
    if len(numbered) != per_hop:
        found_quotas = {action.value: len(papers) for action, papers in paper_found.items()}
        raise ValueError(
            f"expected {per_hop} single-hop cases, selected {len(numbered)}; paper quotas: {found_quotas}"
        )
    return numbered


async def _select_explicit_multi_hop(
    selector: Selector, candidates: list, start_index: int, per_hop: int, case_prefix: str
) -> list[CaseSpec]:
    """per_hop author pairs whose verified shortest coauthor path is >= 2 hops."""
    # Mid-tier ranked authors plus random catalog authors: the very top authors are densely
    # interconnected, so most of their distance-2 candidates verify as direct (1-hop) edges.
    seeds = candidates[10 : 10 + int(1.6 * per_hop)] + candidates[2 * per_hop : int(2.8 * per_hop)]
    adjacency: dict[str, set[str]] = {}
    for seed in seeds:
        result = await selector.probe(QueryAction.COAUTHORS, {"author_id": seed.id})
        neighbors = {
            record["object_id"]
            for record in result.records
            if record["object_id"] in selector.author_by_id
        }
        if not neighbors:
            continue
        adjacency.setdefault(seed.id, set()).update(neighbors)
        for neighbor in neighbors:
            adjacency.setdefault(neighbor, set()).add(seed.id)

    # Sampled-distance-2 pairs; AUTHOR_PATH verification below rejects any pair whose true
    # shortest path is direct (1 hop), so sampled-distance overestimates are safe.
    pair_set: set[tuple[str, str]] = set()
    for source, neighbors in adjacency.items():
        for middle in neighbors:
            for target in adjacency.get(middle, set()):
                if target == source or target not in selector.author_by_id:
                    continue
                pair_set.add(tuple(sorted((source, target))))
    pairs = sorted(pair_set)
    selector.rng.shuffle(pairs)

    # Longer-path candidates (sampled distance 3) so the set exercises the raised 6-hop bound,
    # not only 2-hop bridges. Random 3-step walks keep candidate generation cheap; the sampled
    # graph misses edges, so true hop counts are only trusted after AUTHOR_PATH verification.
    seed_ids = [entity.id for entity in seeds if entity.id in adjacency]
    long_candidates: list[tuple[str, str]] = []
    seen_long: set[tuple[str, str]] = set()
    attempts = 0
    while len(long_candidates) < 400 and attempts < 20000 and seed_ids:
        attempts += 1
        source = selector.rng.choice(seed_ids)
        middle = selector.rng.choice(sorted(adjacency[source]))
        second_options = sorted(adjacency.get(middle, set()) - {source})
        if not second_options:
            continue
        second = selector.rng.choice(second_options)
        far_options = sorted(adjacency.get(second, set()) - {source, middle})
        if not far_options:
            continue
        far = selector.rng.choice(far_options)
        if far in adjacency.get(source, set()) or far not in selector.author_by_id:
            continue
        candidate = tuple(sorted((source, far)))
        if candidate in seen_long or candidate in pair_set:
            continue
        seen_long.add(candidate)
        long_candidates.append(candidate)

    async def verified_hop(left_id: str, right_id: str) -> int | None:
        result = await selector.probe(
            QueryAction.AUTHOR_PATH, {"author_id": left_id, "other_author_id": right_id}
        )
        if not result.records:
            return None
        value = result.records[0].get("value") or {}
        hop_count = value.get("hop_count")
        return hop_count if isinstance(hop_count, int) and hop_count >= 2 else None

    long_quota = max(per_hop // 4, 1)
    selected: list[tuple[str, str, int]] = []
    long_fallback: list[tuple[str, str, int]] = []
    for left_id, right_id in long_candidates:
        if len(selected) >= long_quota:
            break
        hop_count = await verified_hop(left_id, right_id)
        if hop_count is None:
            continue
        if hop_count >= 3:
            selected.append((left_id, right_id, hop_count))
        else:
            long_fallback.append((left_id, right_id, hop_count))
    for left_id, right_id in pairs:
        if len(selected) >= per_hop:
            break
        hop_count = await verified_hop(left_id, right_id)
        if hop_count is None:
            continue
        selected.append((left_id, right_id, hop_count))
    for item in long_fallback:
        if len(selected) >= per_hop:
            break
        selected.append(item)
    if len(selected) < per_hop:
        raise ValueError(f"only {len(selected)} verified >=2-hop author pairs found; need {per_hop}")

    # Interleave hop lengths across the section so surface rotation mixes short and long paths.
    selector.rng.shuffle(selected)
    hop_distribution: dict[int, int] = {}
    specs: list[CaseSpec] = []
    for index, (left_id, right_id, hop_count) in enumerate(selected[:per_hop]):
        hop_distribution[hop_count] = hop_distribution.get(hop_count, 0) + 1
        left, right = selector.author_by_id[left_id], selector.author_by_id[right_id]
        specs.append(
            CaseSpec(
                f"{case_prefix}-{start_index + index:03d}",
                _surface("author_path", index, a=left.name, b=right.name),
                "in_scope",
                "explicit_multi_hop",
                (
                    PlannedAction(
                        QueryAction.AUTHOR_PATH,
                        {"author_id": left_id, "other_author_id": right_id},
                    ),
                ),
                (_mention(left), _mention(right)),
            )
        )
    print(f"explicit multi-hop verified path lengths: {dict(sorted(hop_distribution.items()))}", flush=True)
    return specs


async def _select_implicit_multi_hop(
    selector: Selector, candidates: list, start_index: int, per_hop: int, case_prefix: str
) -> list[CaseSpec]:
    half = per_hop // 2
    specs: list[CaseSpec] = []
    used_coauthor_affiliation: set[str] = set()
    used_profile: set[str] = set()

    for entity in candidates:
        if len(specs) >= half:
            break
        if entity.id in used_coauthor_affiliation:
            continue
        result = await selector.probe(QueryAction.COAUTHOR_AFFILIATIONS, {"author_id": entity.id})
        if not result.records or result.truncated:
            continue
        used_coauthor_affiliation.add(entity.id)
        index = len(specs)
        specs.append(
            CaseSpec(
                f"{case_prefix}-{start_index + index:03d}",
                _surface("coauthor_affiliations", index, a=entity.name),
                "in_scope",
                "implicit_multi_hop",
                (PlannedAction(QueryAction.COAUTHOR_AFFILIATIONS, {"author_id": entity.id}),),
                (_mention(entity),),
            )
        )

    profile_start = len(specs)
    for entity in candidates:
        if len(specs) >= per_hop:
            break
        if entity.id in used_profile:
            continue
        papers = await selector.probe(QueryAction.AUTHOR_PAPERS, {"author_id": entity.id})
        if not papers.records or papers.truncated:
            continue
        affiliations = await selector.probe(QueryAction.AUTHOR_AFFILIATIONS, {"author_id": entity.id})
        if not affiliations.records:
            continue
        used_profile.add(entity.id)
        index = len(specs)
        specs.append(
            CaseSpec(
                f"{case_prefix}-{start_index + index:03d}",
                _surface("author_profile", index - profile_start, a=entity.name),
                "in_scope",
                "implicit_multi_hop",
                (
                    PlannedAction(QueryAction.AUTHOR_PAPERS, {"author_id": entity.id}),
                    PlannedAction(QueryAction.AUTHOR_AFFILIATIONS, {"author_id": entity.id}),
                ),
                (_mention(entity),),
            )
        )
    if len(specs) < per_hop:
        raise ValueError(f"only {len(specs)} implicit multi-hop cases found; need {per_hop}")
    return specs


def _conversation_specs(case_prefix: str) -> list[CaseSpec]:
    questions = [
        ("Xin chào, hôm nay bạn thế nào?", "normal"),
        ("Cảm ơn nhé, bạn có thể giúp mình một chút được không?", "normal"),
        ("Trước khi bắt đầu, bạn giới thiệu ngắn gọn về mình được chứ?", "normal"),
        ("Bạn hiểu gì về AI cho y tế? Mình muốn nghe một bức tranh tổng quan.", "out_of_scope"),
        ("Ngày mai Hà Nội có mưa không nhỉ?", "out_of_scope"),
        ("Mình có ba ngày ở Đà Nẵng, bạn gợi ý lịch trình giúp mình nhé?", "out_of_scope"),
    ]
    return [
        CaseSpec(f"{case_prefix}-{index:03d}", question, interaction_class, None)
        for index, (question, interaction_class) in enumerate(questions, start=1)
    ]


async def build_cases(
    execute: bool, per_hop: int = 50, case_prefix: str = "humanlike-v2"
) -> list[QuestionCase]:
    if not execute:
        raise ValueError("live Neo4j reads require --execute")
    version_tag = case_prefix.rsplit("-", 1)[-1]
    repository = await build_repository("neo4j")
    normalizer = EvidenceNormalizer()
    rng = random.Random(SEED)
    try:
        catalog = await repository.entity_catalog(force_refresh=True)
        selector = Selector(repository, catalog, rng)
        ranked = await selector.ranked_authors()
        candidates = selector.candidate_authors(ranked, per_hop)
        print(f"catalog entities: {len(catalog)}; candidate authors: {len(candidates)}", flush=True)

        specs = _conversation_specs(case_prefix)
        specs += await _select_single_hop(selector, candidates, 7, per_hop, case_prefix)
        single_count = sum(spec.hop_type == "single_hop" for spec in specs)
        if single_count != per_hop:
            raise ValueError(f"expected {per_hop} single-hop cases, selected {single_count}")
        specs += await _select_explicit_multi_hop(
            selector, candidates, 7 + per_hop, per_hop, case_prefix
        )
        specs += await _select_implicit_multi_hop(
            selector, candidates, 7 + 2 * per_hop, per_hop, case_prefix
        )
        for spec in specs:
            _check_question(spec.question)
        print(f"selected {len(specs)} specs with {selector.probe_count} catalog probes", flush=True)

        cases: list[QuestionCase] = []
        for spec in specs:
            facts_by_claim: dict[str, GraphFact] = {}
            fingerprints: list[str] = []
            truncated = False
            record_count = 0
            for planned in spec.actions:
                result = await _run(repository, planned.action, planned.params)
                record_count += len(result.records)
                truncated = truncated or result.truncated
                step = QueryStep(
                    action=planned.action,
                    params={
                        **planned.params,
                        "year_from": planned.params.get("year_from"),
                        "year_to": planned.params.get("year_to"),
                        **(
                            {"direction": planned.params.get("direction", "both")}
                            if planned.action == QueryAction.PAPER_CITATIONS
                            else {}
                        ),
                    },
                    expected_fields=[],
                    limit=100,
                )
                fingerprints.append(step.fingerprint)
                for fact in normalizer.normalize(result.records):
                    facts_by_claim[fact.fact_id] = fact
            facts = list(facts_by_claim.values())
            citations = build_citations(facts)
            values = GroundedAnswerGenerator.canonical_values(facts)
            expected_answer = str(len(values)) if spec.is_count else "; ".join(values)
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
            template_suffix = "_count" if spec.is_count else ""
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
                        answer=expected_answer,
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
                    template_id=(
                        f"humanlike.{spec.hop_type or spec.interaction_class}"
                        f".{version_tag}{template_suffix}"
                    ),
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


def write_query_txt(cases: list[QuestionCase], path: Path) -> None:
    """30 diverse questions in clearly labelled sections (3 normal, 3 out-of-scope, 8 per hop)."""
    normal = [case for case in cases if case.provenance["interaction_class"] == "normal"][:3]
    out_of_scope = [case for case in cases if case.provenance["interaction_class"] == "out_of_scope"][:3]
    single = [case for case in cases if case.provenance["hop_type"] == "single_hop"]
    explicit = [case for case in cases if case.provenance["hop_type"] == "explicit_multi_hop"]
    implicit = [case for case in cases if case.provenance["hop_type"] == "implicit_multi_hop"]
    # Spread the single-hop selection across different intents instead of the first 8.
    single_picked: list[QuestionCase] = []
    seen_intents: set[str] = set()
    for case in single:
        if case.expected_query.intent not in seen_intents:
            single_picked.append(case)
            seen_intents.add(case.expected_query.intent)
        if len(single_picked) == 8:
            break
    sections = [
        ("1. CÂU HỎI THƯỜNG NGÀY (NORMAL)", normal),
        ("2. CÂU HỎI NGOÀI PHẠM VI (OUT OF SCOPE)", out_of_scope),
        ("3. TRONG PHẠM VI — SINGLE-HOP (một bước quan hệ)", single_picked),
        ("4. TRONG PHẠM VI — EXPLICIT MULTI-HOP (hai tác giả được nêu tên, đi qua cầu nối)", explicit[:8]),
        ("5. TRONG PHẠM VI — IMPLICIT MULTI-HOP (thực thể trung gian không được nêu tên)", implicit[:8]),
    ]
    lines: list[str] = []
    number = 1
    for title, section_cases in sections:
        lines.append(f"=== {title} — {len(section_cases)} câu ===")
        for case in section_cases:
            lines.append(f"{number:02d}. {case.question}")
            number += 1
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--per-hop", type=int, default=50, help="questions per hop class (50 or 100)")
    parser.add_argument("--case-prefix", default="humanlike-v2")
    parser.add_argument("--out", type=Path, default=Path("data/splits/humanlike_hop_eval_v2.jsonl"))
    parser.add_argument("--queries", type=Path, default=Path("query.txt"))
    args = parser.parse_args()
    cases = asyncio.run(build_cases(args.execute, args.per_hop, args.case_prefix))
    expected_total = 6 + 3 * args.per_hop
    if len(cases) != expected_total:
        raise ValueError(f"expected exactly {expected_total} cases, found {len(cases)}")
    hop_counts: dict[str, int] = {}
    for case in cases:
        hop = case.provenance.get("hop_type") or case.provenance["interaction_class"]
        hop_counts[hop] = hop_counts.get(hop, 0) + 1
    write_models(args.out, cases)
    write_query_txt(cases, args.queries)
    print(f"wrote {len(cases)} live source-validated cases to {args.out}")
    print(f"groups: {hop_counts}")
    print(f"wrote 30 sectioned questions to {args.queries}")


if __name__ == "__main__":
    main()
