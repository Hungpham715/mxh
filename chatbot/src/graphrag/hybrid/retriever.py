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
import asyncio

# Thư viện regex, dùng để tách từ khóa và tìm từ trong đoạn văn.
# dataclass: tạo class chứa dữ liệu; field: đặt giá trị mặc định cho thuộc tính kiểu list.
# Any: kiểu "bất kỳ", dùng cho các dòng dữ liệu trả về từ Neo4j.
# TYPE_CHECKING: chỉ import kiểu khi kiểm tra kiểu, tránh import vòng với query_keywords.py.
from typing import TYPE_CHECKING, Any

# Giao diện của bộ tạo embedding (Ollama thật hoặc bản giả khi test).
from graphrag.embeddings import EmbeddingProvider

# Bộ chuẩn hóa: đổi các dòng kết quả thành GraphFact dùng chung trong chatbot.
from graphrag.evidence import EvidenceNormalizer

# Kiểu dữ liệu một "sự kiện" lấy từ graph, dùng làm bằng chứng cho câu trả lời.

if TYPE_CHECKING:
    # Bộ trích từ khóa bằng LLM (query_keywords.py import ngược lại file này).
    from graphrag.query_keywords import QueryKeywordExtractor

from graphrag.hybrid.concepts import ExpandedConcept, attach_metadata, concepts_to_records, select_concepts
from graphrag.hybrid.keywords import HybridHit, build_fulltext_query, extract_keywords
from graphrag.hybrid.records import HybridResult, hits_to_records
from graphrag.hybrid.scoring import fuse_and_rerank, split_candidates
from graphrag.hybrid.weights import CANDIDATES_PER_INDEX, CONCEPTS_PER_PAPER, RANKER_RERANK, RANKERS


# Tổng quan: class điều phối toàn bộ quá trình tìm kết hợp. Workflow gọi `search(question)`
# khi graph không trả lời được câu hỏi.
class HybridRetriever:
    def __init__(
        self,
        # Kho truy vấn Neo4j (thật hoặc giả); phải có hybrid_candidates, paper_metadata,
        # paper_concept_edges.
        repository: Any,
        embedder: EmbeddingProvider,  # Bộ tạo embedding cho câu hỏi.
        *,  # Các tham số sau dấu * bắt buộc phải truyền theo tên.
        min_similarity: float,  # Ngưỡng độ giống tối thiểu (mặc định cấu hình là 0,52).
        top_papers: int,  # Số bài tối đa trả về.
        # Tỷ lệ từ khóa tối thiểu để đoạn full-text qua ngưỡng dù cosine thấp (0 = tắt).
        min_keyword_coverage: float = 0.0,
        candidates_per_index: int = CANDIDATES_PER_INDEX,  # Số ứng viên lấy từ mỗi index.
        concepts_per_paper: int = CONCEPTS_PER_PAPER,  # Số node mở rộng mỗi bài (0 = tắt).
        # Bộ trích từ khóa bằng LLM (HYBRID_LLM_KEYWORDS). None = chỉ dùng luật ASCII như cũ.
        keyword_extractor: QueryKeywordExtractor | None = None,
        ranker: str = RANKER_RERANK,  # Cách xếp hạng (HYBRID_RANKER), xem RANKERS.
        alpha: float = 0.5,  # Trọng số vector cho ranker linear (HYBRID_ALPHA).
    ) -> None:
        """Tổng quan: lưu các thành phần và cấu hình cần dùng khi tìm kiếm."""
        # Lưu kho truy vấn Neo4j.
        self.repository = repository
        # Lưu bộ tạo embedding.
        self.embedder = embedder
        # Lưu ngưỡng độ giống.
        self.min_similarity = min_similarity
        # Lưu số bài tối đa.
        self.top_papers = top_papers
        # Lưu ngưỡng tỷ lệ từ khóa cho đường qua ngưỡng bằng từ khóa.
        self.min_keyword_coverage = min_keyword_coverage
        # Lưu số ứng viên mỗi index.
        self.candidates_per_index = candidates_per_index
        # Lưu số node mở rộng mỗi bài.
        self.concepts_per_paper = concepts_per_paper
        # Lưu bộ trích từ khóa bằng LLM (có thể là None).
        self.keyword_extractor = keyword_extractor
        # Lưu cách xếp hạng; báo lỗi ngay khi cấu hình sai thay vì lúc tìm kiếm.
        if ranker not in RANKERS:
            raise ValueError(f"unknown hybrid ranker: {ranker}")
        self.ranker = ranker
        self.alpha = alpha
        # Tạo bộ chuẩn hóa bằng chứng, dùng lại cho mọi lần tìm.
        self.normalizer = EvidenceNormalizer()

    async def search(self, question: str) -> HybridResult:
        """Tổng quan: chạy toàn bộ luồng tìm kết hợp cho một câu hỏi.
        embedding -> từ khóa -> truy vấn Neo4j -> gộp và xếp hạng lại -> chuẩn hóa bằng chứng.
        Nếu model embedding hoặc Neo4j lỗi, lỗi được ném ra để workflow ghi vào trace.
        """
        # Bước 1: tạo embedding cho câu hỏi (gọi Ollama bge-m3).
        query_vector = await self.embedder.embed(question)
        # Bước 2: lấy từ khóa. Mặc định chỉ dùng luật ASCII. Khi bật HYBRID_LLM_KEYWORDS,
        # LLM thêm thuật ngữ tiếng Anh (giữ mọi từ khóa của luật; LLM lỗi thì chỉ dùng luật).
        keyword_source = "rule"
        if self.keyword_extractor is None:
            keywords = extract_keywords(question)
        else:
            extracted = await self.keyword_extractor.extract(question)
            keywords = extracted.keywords
            keyword_source = extracted.source
        # Bước 3: tạo truy vấn full-text từ các từ khóa (None nếu không có từ khóa).
        fulltext_query = build_fulltext_query(keywords)
        # Bước 4: lấy ứng viên của cả 2 index bằng MỘT truy vấn Neo4j (template `hybrid_candidates`,
        # vector UNION ALL full-text). Mỗi dòng chỉ kèm tiêu đề bài; metadata lấy sau khi xếp hạng.
        candidate_rows, fulltext_error = await self._candidates(query_vector, fulltext_query)
        vector_rows, fulltext_rows = split_candidates(candidate_rows)
        # Bước 5: gộp, chấm điểm theo ranker, mỗi bài một đoạn, lọc theo ngưỡng.
        hits = fuse_and_rerank(
            vector_rows,
            fulltext_rows,
            keywords,
            min_similarity=self.min_similarity,
            top_papers=self.top_papers,
            ranker=self.ranker,
            alpha=self.alpha,
            min_keyword_coverage=self.min_keyword_coverage,
        )
        # Bước 6: graph traversal chỉ trên top N bài: metadata (venue, tác giả, năm, link) và
        # node khái niệm Task/Method/Dataset/Topic, 2 truy vấn chạy song song.
        hits, concepts, expansion_error = await self._expand(hits)
        # Bước 7: đổi kết quả sang định dạng graph-fact rồi chuẩn hóa thành bằng chứng.
        facts = self.normalizer.normalize(hits_to_records(hits) + concepts_to_records(hits, concepts))
        # Trả về kết quả kèm số liệu để ghi vào trace.
        return HybridResult(
            hits=hits,
            facts=facts,
            keywords=keywords,
            vector_candidates=len(vector_rows),
            fulltext_candidates=len(fulltext_rows),
            concepts=concepts,
            expansion_error=expansion_error,
            fulltext_error=fulltext_error,
            keyword_source=keyword_source,
        )

    async def _candidates(
        self, query_vector: list[float], fulltext_query: str | None
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Ứng viên của cả 2 index bằng một truy vấn; trả về (các dòng, tên lỗi full-text hoặc None).

        Vector là nguồn chính, full-text là phần phụ. Nếu truy vấn gộp lỗi (vd. Lucene không parse
        được), chạy lại chỉ phần vector và ghi tên lỗi để workflow đưa vào trace. Nếu chính phần vector
        cũng lỗi (Neo4j hoặc index không chạy), lỗi đó được ném ra: workflow ghi `hybrid_unavailable`.
        Chỉ bọc lời gọi Neo4j, không bọc code Python.
        """
        k = self.candidates_per_index
        if not fulltext_query:
            rows = await self.repository.hybrid_candidates(query_vector, None, k)
            return rows, None
        try:
            rows = await self.repository.hybrid_candidates(query_vector, fulltext_query, k)
            return rows, None
        except Exception as error:  # noqa: BLE001 - lỗi được báo ra qua trace.
            fulltext_error = type(error).__name__
        rows = await self.repository.hybrid_candidates(query_vector, None, k)
        return rows, fulltext_error

    async def _expand(
        self, hits: list[HybridHit]
    ) -> tuple[list[HybridHit], list[ExpandedConcept], str | None]:
        """Graph traversal cho top N bài: gắn metadata vào hit và chọn node khái niệm.

        2 truy vấn chạy song song (asyncio.gather). Metadata là phần chính của trích dẫn: lỗi thì ném
        ra như lỗi tìm kiếm. Node khái niệm là phần thêm: lỗi thì vẫn trả các bài, ghi tên lỗi vào
        `expansion_error`, không thay bằng dữ liệu giả. Lỗi trong select_concepts là bug, không bắt.
        """
        if not hits:
            return hits, [], None
        paper_ids = [hit.paper_id for hit in hits]
        expand_concepts = self.concepts_per_paper > 0
        calls = [self.repository.paper_metadata(paper_ids)]
        if expand_concepts:
            calls.append(self.repository.paper_concept_edges(paper_ids))
        results = await asyncio.gather(*calls, return_exceptions=True)

        metadata_rows = results[0]
        if isinstance(metadata_rows, BaseException):
            raise metadata_rows
        hits_with_metadata = attach_metadata(hits, metadata_rows)
        if not expand_concepts:
            return hits_with_metadata, [], None

        edge_rows = results[1]
        if isinstance(edge_rows, Exception):
            return hits_with_metadata, [], type(edge_rows).__name__
        if isinstance(edge_rows, BaseException):
            # Huỷ tác vụ (CancelledError) không phải lỗi truy vấn: ném ra như bình thường.
            raise edge_rows
        concepts = select_concepts(hits_with_metadata, edge_rows, self.concepts_per_paper)
        return hits_with_metadata, concepts, None