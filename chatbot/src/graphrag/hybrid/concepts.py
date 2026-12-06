"""Tìm kết hợp: tìm theo nghĩa (vector) + theo từ khóa trên các đoạn tóm tắt, gộp, xếp hạng lại,
kèm thông tin từ graph.

Luồng xử lý (toàn bộ do code quyết định; LLM không chọn đoạn văn và không viết đoạn văn):
1. Tạo embedding cho câu hỏi (cùng model với embedding của các đoạn tạo ở bước offline).
2. Lấy ứng viên của vector index (theo nghĩa) và full-text index (theo từ khóa) bằng MỘT truy vấn
   Neo4j (`hybrid_candidates`, UNION ALL). Mỗi dòng chỉ kèm tiêu đề bài và điểm gốc của index.
3. Gộp 2 danh sách bằng Reciprocal Rank Fusion (chuẩn phổ biến trong ngành, k=60).
4. Chấm điểm theo HYBRID_RANKER. Mặc định "rerank" (lựa chọn riêng, trọng số ghi ở dưới):
   độ giống cosine chính xác, tỷ lệ từ khóa khớp, và điểm RRF đã chuẩn hóa. Có thêm "naive" và
   "linear" giống 2 ranker của HybridCypherRetriever (chuẩn hóa điểm mỗi nhánh theo max).
5. Mỗi bài chỉ giữ đoạn tốt nhất, loại đoạn không qua ngưỡng, trả về N bài đầu.
6. Graph traversal chỉ trên N bài này: metadata (năm, venue, tác giả, link) và node
   Task/Method/Dataset/Topic, 2 truy vấn chạy song song.
7. Nội dung đoạn được chọn đưa nguyên văn vào câu trả lời và phần nguồn trích dẫn.

Workflow dùng module này theo 2 cách:
- Dự phòng: catalog không trả lời được câu hỏi nội dung -> câu trả lời là compose_hybrid_answer.
- Bổ sung (HYBRID_SUPPLEMENT, mặc định bật): sau mỗi câu trả lời từ catalog, chạy thêm hybrid
  và nối compose_hybrid_supplement vào cuối; câu trả lời catalog và trạng thái không đổi.
"""

# Cho phép dùng kiểu như `list[str]` và `int | None` trong chú thích kiểu ở mọi phiên bản Python 3.
from __future__ import annotations

# asyncio.gather: chạy song song 2 truy vấn mở rộng graph cho top N bài.
# Thư viện regex, dùng để tách từ khóa và tìm từ trong đoạn văn.
# dataclass: tạo class chứa dữ liệu; field: đặt giá trị mặc định cho thuộc tính kiểu list.
from dataclasses import dataclass, replace

# Any: kiểu "bất kỳ", dùng cho các dòng dữ liệu trả về từ Neo4j.
# TYPE_CHECKING: chỉ import kiểu khi kiểm tra kiểu, tránh import vòng với query_keywords.py.
from typing import TYPE_CHECKING, Any

# Giao diện của bộ tạo embedding (Ollama thật hoặc bản giả khi test).

# Bộ chuẩn hóa: đổi các dòng kết quả thành GraphFact dùng chung trong chatbot.

# Kiểu dữ liệu một "sự kiện" lấy từ graph, dùng làm bằng chứng cho câu trả lời.

if TYPE_CHECKING:
    # Bộ trích từ khóa bằng LLM (query_keywords.py import ngược lại file này).
    pass

from graphrag.hybrid.keywords import HybridHit
from graphrag.hybrid.weights import LLM_CONFIDENCE_BAND, LLM_EXTRACTED_NOTE, PREDICATE_LABELS


def attach_metadata(hits: list[HybridHit], metadata_rows: list[dict[str, Any]]) -> list[HybridHit]:
    """Gắn năm, link, venue, tác giả (template `hybrid_paper_metadata`) vào các hit đã xếp hạng.
    Bài không có trong metadata giữ nguyên hit (thông tin để trống, không bịa)."""
    by_paper = {str(row["paper_id"]): row for row in metadata_rows}
    enriched: list[HybridHit] = []
    for hit in hits:
        row = by_paper.get(hit.paper_id)
        if row is None:
            enriched.append(hit)
            continue
        enriched.append(
            replace(
                hit,
                year=row.get("year"),
                url=row.get("url"),
                venue=row.get("venue"),
                authors=[str(name) for name in (row.get("authors") or [])],
                author_count=int(row.get("author_count") or 0),
            )
        )
    return enriched

# Tổng quan: một node khái niệm (Task/Method/Dataset/Topic) tìm được khi đi 1 bước từ một bài
# trong kết quả. Node giữ điểm của bài gốc, giống sơ đồ (node mở rộng mang điểm của node gốc).
@dataclass(frozen=True)
class ExpandedConcept:
    paper_id: str  # Bài gốc trong kết quả hybrid.
    node_id: str  # ID node khái niệm trong graph.
    label: str  # Loại node: Task, Method, Dataset, Topic.
    name: str  # Tên node, lấy nguyên văn từ graph.
    predicate: str  # Tên cạnh thật: ADDRESSES_TASK, USES_METHOD, EVALUATED_ON, HAS_TOPIC.
    shared_by: int  # Số bài trong kết quả cùng nối tới node này.
    node_papers: int  # Tổng số bài trong graph nối tới node này (nhỏ = cụ thể hơn).
    score: float  # Điểm của bài gốc.
    # Mức tin cậy của cạnh: agreement, rule_high, rule_medium, llm_extracted; None với HAS_TOPIC.
    confidence_band: str | None = None
    # Câu nguyên văn trong tóm tắt làm bằng chứng cho cạnh (rỗng nếu graph không có).
    evidence_texts: tuple[str, ...] = ()

    @property
    def llm_extracted(self) -> bool:
        """Cạnh do LLM trích, kém chắc chắn hơn cạnh do luật hoặc nhiều bộ trích đồng ý."""
        return self.confidence_band == LLM_CONFIDENCE_BAND

    def display(self) -> str:
        """Dạng hiển thị "Task: X", thêm "(LLM trích)" nếu cạnh do LLM trích."""
        text = f"{self.label}: {self.name}"
        return f"{text} ({LLM_EXTRACTED_NOTE})" if self.llm_extracted else text


def select_concepts(
    hits: list[HybridHit], edge_rows: list[dict[str, Any]], per_paper: int
) -> list[ExpandedConcept]:
    """Chọn node khái niệm cho từng bài, theo thứ tự bài trong kết quả.

    `edge_rows` là kết quả template `hybrid_paper_concepts`: mỗi dòng là 1 cạnh
    (paper_id, predicate, node_id) kèm confidence_band và evidence_texts của chính cạnh đó.

    Tổng quan: mỗi bài giữ tối đa `per_paper` node. Ưu tiên node mà nhiều bài trong kết quả
    cùng nối tới (ngữ cảnh chung), rồi node cụ thể hơn (ít bài trong graph), rồi theo node_id
    để kết quả cố định. Bỏ dòng có tên cạnh không biết, thiếu tên, hoặc bài không có trong kết quả.
    """
    if per_paper <= 0 or not hits:
        return []
    hit_ids = {hit.paper_id for hit in hits}
    scores = {hit.paper_id: hit.score for hit in hits}
    # Lọc dòng hợp lệ trước, để đếm đúng số bài trong kết quả cùng nối tới mỗi node.
    valid_rows: list[tuple[str, str, str, str, str, dict[str, Any]]] = []
    papers_per_node: dict[str, set[str]] = {}
    for row in edge_rows:
        predicate = str(row.get("predicate") or "")
        label = PREDICATE_LABELS.get(predicate)
        paper_id = str(row.get("paper_id") or "")
        node_id = str(row.get("node_id") or "")
        name = str(row.get("name") or "").strip()
        if label is None or not name or not node_id or paper_id not in hit_ids:
            continue
        valid_rows.append((paper_id, node_id, label, name, predicate, row))
        papers_per_node.setdefault(node_id, set()).add(paper_id)
    # paper_id -> danh sách node của bài đó.
    by_paper: dict[str, list[ExpandedConcept]] = {}
    for paper_id, node_id, label, name, predicate, row in valid_rows:
        evidence = row.get("evidence_texts") or []
        band = row.get("confidence_band")
        by_paper.setdefault(paper_id, []).append(
            ExpandedConcept(
                paper_id=paper_id,
                node_id=node_id,
                label=label,
                name=name,
                predicate=predicate,
                shared_by=len(papers_per_node[node_id]),
                node_papers=int(row.get("node_papers") or 0),
                score=scores[paper_id],
                confidence_band=str(band) if band else None,
                evidence_texts=tuple(str(text) for text in evidence if isinstance(text, str) and text),
            )
        )
    selected: list[ExpandedConcept] = []
    for hit in hits:
        candidates = by_paper.get(hit.paper_id, [])
        candidates.sort(key=lambda c: (-c.shared_by, c.node_papers, c.node_id))
        seen_nodes: set[str] = set()
        for concept in candidates:
            if concept.node_id in seen_nodes:
                continue
            seen_nodes.add(concept.node_id)
            selected.append(concept)
            if len(seen_nodes) >= per_paper:
                break
    return selected


def concepts_to_records(hits: list[HybridHit], concepts: list[ExpandedConcept]) -> list[dict[str, Any]]:
    """Đổi node mở rộng thành dòng graph-fact: "bài --CẠNH--> node", trích dẫn trỏ về bài gốc."""
    papers = {hit.paper_id: hit for hit in hits}
    records = []
    for concept in concepts:
        hit = papers[concept.paper_id]
        sources = []
        if hit.url:
            sources.append({"paper_id": hit.paper_id, "title": hit.title, "url": hit.url})
        records.append(
            {
                "subject_id": concept.paper_id,
                "predicate": concept.predicate,
                "object_id": concept.node_id,
                "value": {
                    "name": concept.name,
                    "label": concept.label,
                    "expanded_from": "hybrid-search",  # Đánh dấu fact đến từ bước mở rộng.
                    "shared_by": concept.shared_by,
                    "score": concept.score,
                    # Mức tin cậy của cạnh, để UI và người đọc phân biệt cạnh do LLM trích.
                    "confidence_band": concept.confidence_band,
                    # Câu nguồn: build_citations dùng trường này để tạo evidence span cho trích dẫn.
                    "evidence_texts": list(concept.evidence_texts),
                    "sources": sources,
                },
                "paper_ids": [concept.paper_id],
                "source_url": hit.url,
                "year": hit.year,
                "title": hit.title,
            }
        )
    return records
