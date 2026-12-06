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
import re

# dataclass: tạo class chứa dữ liệu; field: đặt giá trị mặc định cho thuộc tính kiểu list.
from dataclasses import dataclass, field, replace

# Any: kiểu "bất kỳ", dùng cho các dòng dữ liệu trả về từ Neo4j.
# TYPE_CHECKING: chỉ import kiểu khi kiểm tra kiểu, tránh import vòng với query_keywords.py.
from typing import TYPE_CHECKING, Any

# Giao diện của bộ tạo embedding (Ollama thật hoặc bản giả khi test).
from graphrag.embeddings import EmbeddingProvider

# Bộ chuẩn hóa: đổi các dòng kết quả thành GraphFact dùng chung trong chatbot.
from graphrag.evidence import EvidenceNormalizer

# Kiểu dữ liệu một "sự kiện" lấy từ graph, dùng làm bằng chứng cho câu trả lời.
from graphrag.models import GraphFact

if TYPE_CHECKING:
    # Bộ trích từ khóa bằng LLM (query_keywords.py import ngược lại file này).
    from graphrag.query_keywords import QueryKeywordExtractor as QueryKeywordExtractor

from graphrag.hybrid.concepts import (
    ExpandedConcept,
    attach_metadata,
    concepts_to_records,
    select_concepts,
)
from graphrag.hybrid.keywords import (
    _CORPUS_STOPWORDS,
    _ENGLISH_STOPWORDS,
    _LUCENE_SPECIAL,
    _STOPWORDS,
    _VIETNAMESE_NO_TONE_STOPWORDS,
    HybridHit,
    build_fulltext_query,
    extract_keywords,
)
from graphrag.hybrid.records import (
    HybridResult,
    _hit_lines,
    compose_hybrid_answer,
    compose_hybrid_supplement,
    hits_to_records,
)
from graphrag.hybrid.retriever import (
    HybridRetriever,
)
from graphrag.hybrid.scoring import (
    _keyword_coverage,
    _matched_keyword_count,
    _max_normalized,
    _passes_keyword_floor,
    _ranker_score,
    _raw_cosine,
    fuse_and_rerank,
    split_candidates,
)
from graphrag.hybrid.weights import (
    CANDIDATES_PER_INDEX,
    CONCEPT_PREDICATES,
    CONCEPTS_PER_PAPER,
    KEYWORD_FLOOR_MIN_MATCHES,
    LLM_CONFIDENCE_BAND,
    LLM_EXTRACTED_NOTE,
    PREDICATE_LABELS,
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

__all__ = [
    '_CORPUS_STOPWORDS',
    '_ENGLISH_STOPWORDS',
    '_LUCENE_SPECIAL',
    '_STOPWORDS',
    '_VIETNAMESE_NO_TONE_STOPWORDS',
    '_hit_lines',
    '_keyword_coverage',
    '_matched_keyword_count',
    '_max_normalized',
    '_passes_keyword_floor',
    '_ranker_score',
    '_raw_cosine',
    'Any',
    'CANDIDATES_PER_INDEX',
    'CONCEPTS_PER_PAPER',
    'CONCEPT_PREDICATES',
    'EmbeddingProvider',
    'EvidenceNormalizer',
    'ExpandedConcept',
    'GraphFact',
    'HybridHit',
    'HybridResult',
    'HybridRetriever',
    'KEYWORD_FLOOR_MIN_MATCHES',
    'LLM_CONFIDENCE_BAND',
    'LLM_EXTRACTED_NOTE',
    'PREDICATE_LABELS',
    'RANKERS',
    'RANKER_LINEAR',
    'RANKER_NAIVE',
    'RANKER_RERANK',
    'RANKER_RRF',
    'RRF_K',
    'TYPE_CHECKING',
    'WEIGHT_FUSED_RANK',
    'WEIGHT_KEYWORDS',
    'WEIGHT_SIMILARITY',
    'annotations',
    'asyncio',
    'attach_metadata',
    'build_fulltext_query',
    'compose_hybrid_answer',
    'compose_hybrid_supplement',
    'concepts_to_records',
    'dataclass',
    'extract_keywords',
    'field',
    'fuse_and_rerank',
    'hits_to_records',
    're',
    'replace',
    'select_concepts',
    'split_candidates',
]
