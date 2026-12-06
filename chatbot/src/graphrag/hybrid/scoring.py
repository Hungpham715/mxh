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
import re

# dataclass: tạo class chứa dữ liệu; field: đặt giá trị mặc định cho thuộc tính kiểu list.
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
from graphrag.hybrid.weights import (
    KEYWORD_FLOOR_MIN_MATCHES,
    RANKER_LINEAR,
    RANKER_NAIVE,
    RANKER_RERANK,
    RANKER_RRF,
    RANKERS,
    RRF_K,
    WEIGHT_FUSED_RANK,
    WEIGHT_KEYWORDS,
    WEIGHT_SIMILARITY,
)


def _raw_cosine(neo4j_similarity: float | None) -> float:
    """Neo4j trả cosine đã đổi sang khoảng [0, 1] theo công thức (1 + cos) / 2; đổi lại về [-1, 1].

    Tổng quan: đưa độ giống về thang cosine gốc, để so sánh được với ngưỡng min_similarity.
    """
    # Không có giá trị thì coi như không giống chút nào.
    if neo4j_similarity is None:
        return 0.0
    # Đảo ngược công thức của Neo4j: cos = 2 * s - 1.
    return 2.0 * float(neo4j_similarity) - 1.0


def _keyword_coverage(keywords: list[str], text: str) -> float:
    """Tổng quan: tính tỷ lệ từ khóa xuất hiện trong văn bản, khoảng [0, 1].
    Ví dụ 3 từ khóa, văn bản chứa 2 từ -> 0,67. Chỉ tính khi khớp nguyên từ, không khớp một phần.
    """
    # Câu hỏi không có từ khóa thì tỷ lệ là 0 (tránh chia cho 0).
    if not keywords:
        return 0.0
    # Tỷ lệ = số từ khóa khớp / tổng số từ khóa.
    return _matched_keyword_count(keywords, text) / len(keywords)


def _matched_keyword_count(keywords: list[str], text: str) -> int:
    """Số từ khóa xuất hiện nguyên từ trong văn bản (không phân biệt hoa thường)."""
    # Đưa văn bản về chữ thường để so sánh không phân biệt hoa thường.
    haystack = text.casefold()
    # Đếm số từ khóa tìm thấy.
    matched = 0
    for keyword in keywords:
        # (?<!\w) và (?!\w): trước và sau từ khóa không được là chữ, để "BERT" không khớp "RoBERTa".
        if re.search(rf"(?<!\w){re.escape(keyword.casefold())}(?!\w)", haystack):
            matched += 1
    return matched


def _passes_keyword_floor(hit: HybridHit, keywords: list[str], min_keyword_coverage: float) -> bool:
    """Đoạn do full-text tìm ra, khớp đủ tỷ lệ và đủ số từ khóa: được giữ dù cosine dưới ngưỡng.

    min_keyword_coverage <= 0 nghĩa là tắt đường này (chỉ dùng ngưỡng cosine như trước).
    """
    if min_keyword_coverage <= 0:
        return False
    if "fulltext" not in hit.sources:
        return False
    if hit.keyword_coverage < min_keyword_coverage:
        return False
    matched = _matched_keyword_count(keywords, f"{hit.title} {hit.passage}")
    return matched >= KEYWORD_FLOOR_MIN_MATCHES


def _max_normalized(score: float | None, max_score: float) -> float:
    """Điểm chia cho điểm lớn nhất của nhánh; 0 khi nhánh không tìm ra đoạn hoặc max không dương."""
    if score is None or max_score <= 0:
        return 0.0
    return score / max_score


def _ranker_score(
    ranker: str,
    *,
    alpha: float,
    similarity: float,  # Cosine gốc, khoảng [-1, 1].
    coverage: float,  # Tỷ lệ từ khóa khớp, khoảng [0, 1].
    fused: float,  # RRF chuẩn hóa, khoảng [0, 1].
    vector_norm: float,  # Điểm vector / max điểm vector.
    fulltext_norm: float,  # Điểm full-text / max điểm full-text.
) -> float:
    """Điểm dùng để sắp xếp, theo ranker đã chọn (xem RANKERS)."""
    if ranker == RANKER_RRF:
        return fused
    if ranker == RANKER_NAIVE:
        return max(vector_norm, fulltext_norm)
    if ranker == RANKER_LINEAR:
        return alpha * vector_norm + (1.0 - alpha) * fulltext_norm
    # Mặc định (rerank): nghĩa là chính, từ khóa và RRF là phụ.
    return WEIGHT_SIMILARITY * similarity + WEIGHT_KEYWORDS * coverage + WEIGHT_FUSED_RANK * fused


def fuse_and_rerank(
    vector_rows: list[dict[str, Any]],  # Ứng viên từ vector index, đã sắp theo điểm giảm dần.
    fulltext_rows: list[dict[str, Any]],  # Ứng viên từ full-text index, đã sắp theo điểm giảm dần.
    keywords: list[str],  # Từ khóa đã tách từ câu hỏi.
    *,  # Các tham số sau dấu * bắt buộc phải truyền theo tên.
    min_similarity: float,  # Ngưỡng độ giống tối thiểu; bài dưới ngưỡng bị loại.
    top_papers: int,  # Số bài tối đa trả về.
    # Cách xếp hạng: rerank (mặc định), rrf, naive, linear (xem RANKERS).
    ranker: str = RANKER_RERANK,
    # Trọng số nhánh vector cho ranker linear, khoảng [0, 1].
    alpha: float = 0.5,
    # Đường qua ngưỡng bằng từ khóa cho đoạn do full-text tìm ra; 0 = tắt (chỉ dùng ngưỡng cosine).
    min_keyword_coverage: float = 0.0,
) -> list[HybridHit]:
    """Gộp 2 danh sách ứng viên, chấm điểm theo `ranker`, mỗi bài giữ 1 đoạn, lọc theo ngưỡng.

    Tổng quan gồm 3 bước:
    1. Gộp: mỗi đoạn được cộng điểm RRF = 1 / (60 + thứ hạng) từ mỗi danh sách có chứa nó, và giữ
       điểm gốc của từng index (`retrieval_score`) để chuẩn hóa theo max của nhánh.
    2. Chấm điểm theo ranker (xem _ranker_score). Mặc định: 0,70 * cosine + 0,15 * tỷ lệ từ khóa
       + 0,15 * RRF chuẩn hóa.
    3. Lọc: sắp theo điểm, mỗi bài chỉ giữ đoạn điểm cao nhất, lấy top_papers bài. Một đoạn qua
       ngưỡng khi cosine >= min_similarity, HOẶC khi qua đường từ khóa (_passes_keyword_floor),
       để nhánh full-text tự mang về được kết quả như nhánh vector.
    """
    if ranker not in RANKERS:
        raise ValueError(f"unknown hybrid ranker: {ranker}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    # chunk_id -> dòng dữ liệu của đoạn đó (giữ dòng gặp đầu tiên).
    candidates: dict[str, dict[str, Any]] = {}
    # chunk_id -> tổng điểm RRF.
    rrf: dict[str, float] = {}
    # chunk_id -> danh sách index đã tìm ra đoạn này.
    sources: dict[str, list[str]] = {}
    # Tên index -> (chunk_id -> điểm gốc của index đó). Dùng cho ranker naive và linear.
    index_scores: dict[str, dict[str, float]] = {"vector": {}, "fulltext": {}}
    # Duyệt lần lượt danh sách vector rồi danh sách full-text.
    for list_name, rows in (("vector", vector_rows), ("fulltext", fulltext_rows)):
        # Thứ hạng bắt đầu từ 1 (đoạn đầu danh sách là hạng 1).
        for rank, row in enumerate(rows, start=1):
            # ID của đoạn, đổi sang chuỗi để làm khóa dict.
            chunk_id = str(row["chunk_id"])
            # Lưu dòng dữ liệu nếu đoạn này chưa có (đoạn xuất hiện ở cả 2 danh sách chỉ lưu 1 lần).
            candidates.setdefault(chunk_id, row)
            # Cộng điểm RRF: đoạn có ở cả 2 danh sách sẽ được cộng 2 lần, nên điểm cao hơn.
            rrf[chunk_id] = rrf.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
            # Ghi nhận danh sách đã tìm ra đoạn này.
            sources.setdefault(chunk_id, []).append(list_name)
            # Điểm gốc của index (vector: cosine đã đổi sang [0, 1]; full-text: điểm Lucene).
            index_scores[list_name][chunk_id] = float(row.get("retrieval_score") or 0.0)
    # Cả 2 danh sách đều rỗng thì không có kết quả.
    if not candidates:
        return []

    # Điểm RRF lớn nhất, dùng để chuẩn hóa điểm RRF về khoảng [0, 1].
    max_rrf = max(rrf.values())
    # Điểm gốc lớn nhất của mỗi nhánh, dùng để chuẩn hóa theo max như mẫu Neo4j.
    max_vector_score = max(index_scores["vector"].values(), default=0.0)
    max_fulltext_score = max(index_scores["fulltext"].values(), default=0.0)
    # Danh sách các kết quả đã chấm điểm.
    scored: list[HybridHit] = []
    for chunk_id, row in candidates.items():
        # Độ giống cosine trên thang gốc [-1, 1].
        similarity = _raw_cosine(row.get("similarity"))
        # Nội dung đoạn văn (chuỗi rỗng nếu thiếu).
        text = str(row.get("text") or "")
        # Tiêu đề bài báo (chuỗi rỗng nếu thiếu).
        title = str(row.get("title") or "")
        # Tỷ lệ từ khóa khớp, tính trên cả tiêu đề và đoạn văn.
        coverage = _keyword_coverage(keywords, f"{title} {text}")
        # Điểm RRF chuẩn hóa: đoạn có RRF cao nhất được 1,0.
        fused = rrf[chunk_id] / max_rrf
        # Điểm gốc của mỗi nhánh chia cho max của nhánh (0 nếu nhánh không tìm ra đoạn này).
        vector_norm = _max_normalized(index_scores["vector"].get(chunk_id), max_vector_score)
        fulltext_norm = _max_normalized(index_scores["fulltext"].get(chunk_id), max_fulltext_score)
        score = _ranker_score(
            ranker,
            alpha=alpha,
            similarity=similarity,
            coverage=coverage,
            fused=fused,
            vector_norm=vector_norm,
            fulltext_norm=fulltext_norm,
        )
        # Tạo đối tượng kết quả, làm tròn các điểm số tới 4 chữ số thập phân.
        scored.append(
            HybridHit(
                paper_id=str(row["paper_id"]),
                chunk_id=chunk_id,
                title=title,
                passage=text,
                year=row.get("year"),
                url=row.get("url"),
                venue=row.get("venue"),
                authors=[str(name) for name in (row.get("authors") or [])],  # Đổi từng tên sang chuỗi.
                author_count=int(row.get("author_count") or 0),
                similarity=round(similarity, 4),
                keyword_coverage=round(coverage, 4),
                fused_rank_score=round(fused, 4),
                score=round(score, 4),
                sources=sources[chunk_id],
            )
        )

    # Sắp theo điểm giảm dần; khi bằng điểm thì theo paper_id rồi chunk_id để kết quả luôn cố định.
    scored.sort(key=lambda hit: (-hit.score, hit.paper_id, hit.chunk_id))
    # Kết quả cuối: mỗi bài một đoạn.
    best_per_paper: list[HybridHit] = []
    # Các bài đã có đoạn trong kết quả.
    seen_papers: set[str] = set()
    for hit in scored:
        # Bài đã có đoạn điểm cao hơn rồi thì bỏ qua đoạn này.
        if hit.paper_id in seen_papers:
            continue
        # Đoạn không đủ liên quan theo nghĩa và cũng không khớp đủ từ khóa thì bỏ.
        passes_similarity = hit.similarity >= min_similarity
        passes_keywords = _passes_keyword_floor(hit, keywords, min_keyword_coverage)
        if not passes_similarity and not passes_keywords:
            continue
        # Đánh dấu bài đã được chọn và thêm đoạn vào kết quả.
        seen_papers.add(hit.paper_id)
        best_per_paper.append(hit)
        # Đủ số bài cần lấy thì dừng.
        if len(best_per_paper) >= top_papers:
            break
    # Trả về danh sách bài đã lọc, theo thứ tự điểm giảm dần.
    return best_per_paper


def split_candidates(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Tách kết quả của truy vấn gộp thành 2 danh sách (vector, full-text), mỗi danh sách sắp theo
    điểm của index giảm dần (rồi chunk_id), vì thứ hạng trong từng danh sách dùng cho RRF."""
    vector_rows = [row for row in rows if row.get("source") == "vector"]
    fulltext_rows = [row for row in rows if row.get("source") == "fulltext"]
    for source_rows in (vector_rows, fulltext_rows):
        source_rows.sort(key=lambda row: (-float(row.get("retrieval_score") or 0.0), str(row["chunk_id"])))
    return vector_rows, fulltext_rows
