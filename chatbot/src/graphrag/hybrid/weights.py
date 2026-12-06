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
# Any: kiểu "bất kỳ", dùng cho các dòng dữ liệu trả về từ Neo4j.
# TYPE_CHECKING: chỉ import kiểu khi kiểm tra kiểu, tránh import vòng với query_keywords.py.
from typing import TYPE_CHECKING

# Giao diện của bộ tạo embedding (Ollama thật hoặc bản giả khi test).

# Bộ chuẩn hóa: đổi các dòng kết quả thành GraphFact dùng chung trong chatbot.

# Kiểu dữ liệu một "sự kiện" lấy từ graph, dùng làm bằng chứng cho câu trả lời.

if TYPE_CHECKING:
    # Bộ trích từ khóa bằng LLM (query_keywords.py import ngược lại file này).
    pass


# Hằng số k trong công thức RRF: điểm = 1 / (k + thứ hạng). 60 là giá trị chuẩn trong bài báo gốc.
RRF_K = 60
# Trọng số xếp hạng lại (lựa chọn riêng, chỉnh theo bài kiểm tra tìm kiếm trong reports/hybrid).
# Độ giống về nghĩa là tín hiệu chính, vì câu hỏi bằng tiếng Việt còn tóm tắt bằng tiếng Anh.
# Từ khóa và điểm RRF giúp phân định khi điểm gần bằng nhau, ưu tiên đoạn mà cả 2 index cùng tìm ra.
WEIGHT_SIMILARITY = 0.70  # 70% cho độ giống về nghĩa (cosine).
WEIGHT_KEYWORDS = 0.15  # 15% cho tỷ lệ từ khóa khớp.
WEIGHT_FUSED_RANK = 0.15  # 15% cho điểm RRF đã chuẩn hóa.

# Các cách xếp hạng (HYBRID_RANKER). Mặc định là "rerank".
# - rerank: RRF + điểm tổng 0,70/0,15/0,15 ở trên (lựa chọn riêng, chỉnh theo reports/hybrid).
# - rrf: chỉ điểm RRF chuẩn hóa (dùng khi đánh giá so sánh).
# - naive: giống ranker NAIVE của HybridCypherRetriever: điểm mỗi nhánh chia cho điểm lớn nhất của
#   nhánh đó, đoạn có ở cả 2 nhánh lấy điểm lớn hơn.
# - linear: giống ranker LINEAR: alpha * điểm vector chuẩn hóa + (1 - alpha) * điểm full-text chuẩn hóa
#   (nhánh không tìm ra đoạn thì tính 0).
RANKER_RERANK = "rerank"
RANKER_RRF = "rrf"
RANKER_NAIVE = "naive"
RANKER_LINEAR = "linear"
RANKERS = (RANKER_RERANK, RANKER_RRF, RANKER_NAIVE, RANKER_LINEAR)

# Số ứng viên lấy từ mỗi index (vector và full-text) trước khi gộp.
CANDIDATES_PER_INDEX = 30

# Đường qua ngưỡng bằng từ khóa (gap 2): đoạn do full-text tìm ra được giữ dù cosine dưới ngưỡng,
# nếu khớp đủ tỷ lệ từ khóa (min_keyword_coverage) và ít nhất số từ khóa này.
# Cần ít nhất 2 từ để 1 từ chung chung (vd "learning") không kéo theo mọi đoạn có chứa nó.
KEYWORD_FLOOR_MIN_MATCHES = 2

# Số node khái niệm tối đa giữ cho mỗi bài ở bước mở rộng graph (0 = tắt bước này).
CONCEPTS_PER_PAPER = 3
# Loại node khái niệm -> tên cạnh thật trong graph (Paper -[cạnh]-> node).
# Dùng tên cạnh thật làm predicate để EvidenceNormalizer gắn đúng câu lưu ý.
CONCEPT_PREDICATES = {
    "Task": "ADDRESSES_TASK",
    "Method": "USES_METHOD",
    "Dataset": "EVALUATED_ON",
    "Topic": "HAS_TOPIC",
}
# Chiều ngược lại: tên cạnh (Cypher trả về trực tiếp) -> loại node để hiển thị.
PREDICATE_LABELS = {predicate: label for label, predicate in CONCEPT_PREDICATES.items()}
# Mức tin cậy của cạnh do LLM trích từ tóm tắt; các mức khác do luật hoặc nhiều bộ trích đồng ý.
LLM_CONFIDENCE_BAND = "llm_extracted"
# Nhãn hiện cạnh `llm_extracted` trong câu trả lời, để người dùng biết dữ kiện kém chắc chắn hơn.
LLM_EXTRACTED_NOTE = "LLM trích"
