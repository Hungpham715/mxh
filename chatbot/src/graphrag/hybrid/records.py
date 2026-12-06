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
from dataclasses import dataclass, field

# Any: kiểu "bất kỳ", dùng cho các dòng dữ liệu trả về từ Neo4j.
# TYPE_CHECKING: chỉ import kiểu khi kiểm tra kiểu, tránh import vòng với query_keywords.py.
from typing import TYPE_CHECKING, Any

# Giao diện của bộ tạo embedding (Ollama thật hoặc bản giả khi test).
# Bộ chuẩn hóa: đổi các dòng kết quả thành GraphFact dùng chung trong chatbot.
# Kiểu dữ liệu một "sự kiện" lấy từ graph, dùng làm bằng chứng cho câu trả lời.
from graphrag.models import GraphFact

if TYPE_CHECKING:
    # Bộ trích từ khóa bằng LLM (query_keywords.py import ngược lại file này).
    pass

from graphrag.hybrid.concepts import ExpandedConcept
from graphrag.hybrid.keywords import HybridHit


def hits_to_records(hits: list[HybridHit]) -> list[dict[str, Any]]:
    """Đổi kết quả thành các dòng graph-fact (cùng định dạng với dòng trả về từ Cypher trong catalog)
    để đưa vào bộ chuẩn hóa bằng chứng (evidence normalizer).

    Tổng quan: mỗi HybridHit thành một dict dạng "hybrid-search --SEMANTIC_MATCH--> bài báo",
    để phần còn lại của chatbot xử lý giống hệt kết quả tìm trên graph.
    """
    # Danh sách dòng kết quả.
    records = []
    for hit in hits:
        # Nguồn trích dẫn: chỉ thêm khi bài có link.
        sources = []
        if hit.url:
            sources.append({"paper_id": hit.paper_id, "title": hit.title, "url": hit.url})
        records.append(
            {
                "subject_id": "hybrid-search",  # Đầu quan hệ: đánh dấu kết quả đến từ tìm kết hợp.
                "predicate": "SEMANTIC_MATCH",  # Tên quan hệ: "khớp theo nội dung".
                "object_id": hit.paper_id,  # Cuối quan hệ: bài báo tìm được.
                "value": {  # Chi tiết của kết quả.
                    "name": hit.title,  # Tên hiển thị.
                    "title": hit.title,  # Tiêu đề bài báo.
                    "passage": hit.passage,  # Đoạn văn khớp nhất.
                    "chunk_id": hit.chunk_id,  # ID đoạn văn.
                    "authors": hit.authors,  # Tối đa 3 tác giả đầu.
                    "author_count": hit.author_count,  # Tổng số tác giả.
                    "venue": hit.venue,  # Nơi đăng.
                    "similarity": hit.similarity,  # Độ giống cosine.
                    "keyword_coverage": hit.keyword_coverage,  # Tỷ lệ từ khóa khớp.
                    "score": hit.score,  # Điểm tổng.
                    "matched_by": hit.sources,  # Index nào đã tìm ra: vector, fulltext.
                    "evidence_texts": [hit.passage],  # Đoạn văn dùng làm bằng chứng.
                    "sources": sources,  # Nguồn trích dẫn (link bài báo).
                },
                "paper_ids": [hit.paper_id],  # Danh sách bài liên quan (ở đây chỉ 1 bài).
                "source_url": hit.url,  # Link bài báo.
                "year": hit.year,  # Năm xuất bản.
                "title": hit.title,  # Tiêu đề bài báo.
            }
        )
    # Trả về danh sách dòng để đưa vào EvidenceNormalizer.
    return records


def compose_hybrid_answer(hits: list[HybridHit], concepts: list[ExpandedConcept] | None = None) -> str:
    """Ghép câu trả lời tiếng Việt theo mẫu cố định; tiêu đề và đoạn văn chép nguyên văn từ Neo4j.

    Tổng quan: câu mở đầu -> danh sách đánh số từng bài (tiêu đề, năm, venue, tác giả,
    đoạn văn liên quan) -> câu lưu ý. Không gọi LLM, nên không có nội dung bịa.
    """
    # Câu mở đầu, có số lượng bài tìm được, rồi một dòng trống.
    lines = [
        "Dạ, graph không có nhãn khớp trực tiếp với câu hỏi này, nên em tìm trong nội dung tóm tắt "
        f"các bài báo (kết hợp tìm theo nghĩa và theo từ khóa) và thấy {len(hits)} bài liên quan "
        "nhất ạ:",
        "",
    ]
    lines.extend(_hit_lines(hits, concepts))
    # Câu lưu ý cuối: đây là kết quả gần nghĩa, không phải danh sách đầy đủ.
    lines.append(
        "Lưu ý: đây là các bài có nội dung gần với câu hỏi nhất, xếp theo độ liên quan; "
        "không phải danh sách đầy đủ hay nhãn chủ đề chính thức của graph."
    )
    # Nối các dòng thành một chuỗi.
    return "\n".join(lines)


def compose_hybrid_supplement(hits: list[HybridHit], concepts: list[ExpandedConcept] | None = None) -> str:
    """Khối "tài liệu liên quan" nối sau câu trả lời từ catalog (HYBRID_SUPPLEMENT).

    Tổng quan: tiêu đề khối -> cùng danh sách bài như compose_hybrid_answer -> câu lưu ý rằng
    khối này là ngữ cảnh bổ sung, không thay đổi câu trả lời phía trên. Không gọi LLM.
    """
    lines = [
        f"Tài liệu liên quan (tìm theo nội dung tóm tắt, kết hợp nghĩa và từ khóa) — {len(hits)} bài:",
        "",
    ]
    lines.extend(_hit_lines(hits, concepts))
    lines.append(
        "Lưu ý: phần này là ngữ cảnh bổ sung xếp theo độ liên quan nội dung; "
        "câu trả lời phía trên chỉ dựa trên truy vấn graph."
    )
    return "\n".join(lines)


def _hit_lines(hits: list[HybridHit], concepts: list[ExpandedConcept] | None) -> list[str]:
    """Các dòng mô tả từng bài (tiêu đề, đoạn văn, node mở rộng) và dòng khái niệm chung."""
    lines: list[str] = []
    # Đánh số bài từ 1.
    for index, hit in enumerate(hits, start=1):
        # Các thông tin phụ ghi trong ngoặc: năm, venue.
        details = []
        if hit.year:
            details.append(str(hit.year))
        if hit.venue:
            details.append(hit.venue)
        # Ghép thành " (2023, ACL)", hoặc chuỗi rỗng nếu không có thông tin.
        detail_text = f" ({', '.join(details)})" if details else ""
        # Phần tác giả: " — Tên A, Tên B, Tên C".
        author_text = ""
        if hit.authors:
            author_text = " — " + ", ".join(hit.authors)
            # Bài có nhiều tác giả hơn số tên đã hiện thì thêm "và cộng sự".
            if hit.author_count > len(hit.authors):
                author_text += " và cộng sự"
        # Dòng tiêu đề bài: "1. Tiêu đề (năm, venue) — tác giả".
        lines.append(f"{index}. {hit.title}{detail_text}{author_text}")
        # Dòng đoạn văn liên quan, trích nguyên văn.
        lines.append(f"   > Đoạn liên quan: “{hit.passage}”")
        # Dòng node mở rộng từ graph (nếu có): "Task: X · Method: Y".
        related = [c for c in concepts or [] if c.paper_id == hit.paper_id]
        if related:
            joined = " · ".join(c.display() for c in related)
            lines.append(f"   > Liên quan trong graph: {joined}")
        # Dòng trống ngăn cách giữa các bài.
        lines.append("")
    # Node mà từ 2 bài trở lên cùng nối tới: ngữ cảnh chung của các kết quả.
    # Gom theo node: node chỉ ghi "(LLM trích)" khi mọi cạnh tới nó trong kết quả đều do LLM trích.
    shared: dict[str, ExpandedConcept] = {}
    for concept in concepts or []:
        if concept.shared_by < 2:
            continue
        current = shared.get(concept.node_id)
        if current is None or (current.llm_extracted and not concept.llm_extracted):
            shared[concept.node_id] = concept
    if shared:
        joined = " · ".join(c.display() for c in shared.values())
        lines.append(f"Khái niệm chung giữa các bài: {joined}")
        lines.append("")
    return lines


# Tổng quan: kết quả đầy đủ của một lần tìm kết hợp, gồm cả số liệu để ghi vào trace.
@dataclass(frozen=True)
class HybridResult:
    hits: list[HybridHit]  # Các bài tìm được, đã xếp hạng.
    facts: list[GraphFact]  # Bằng chứng đã chuẩn hóa, dùng cho câu trả lời và trích dẫn.
    keywords: list[str]  # Từ khóa đã tách từ câu hỏi.
    vector_candidates: int  # Số ứng viên vector index trả về.
    fulltext_candidates: int  # Số ứng viên full-text index trả về.
    concepts: list[ExpandedConcept] = field(default_factory=list)  # Node mở rộng từ graph.
    expansion_error: str | None = None  # Tên lỗi nếu bước mở rộng thất bại.
    fulltext_error: str | None = None  # Tên lỗi nếu truy vấn full-text thất bại (vẫn giữ vector).
    # Nguồn từ khóa: "rule" (luật ASCII), "llm", "llm_empty", hoặc "rule_only:<lỗi>".
    keyword_source: str = "rule"
