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
from dataclasses import dataclass, field

# Any: kiểu "bất kỳ", dùng cho các dòng dữ liệu trả về từ Neo4j.
# TYPE_CHECKING: chỉ import kiểu khi kiểm tra kiểu, tránh import vòng với query_keywords.py.
from typing import TYPE_CHECKING

# Giao diện của bộ tạo embedding (Ollama thật hoặc bản giả khi test).

# Bộ chuẩn hóa: đổi các dòng kết quả thành GraphFact dùng chung trong chatbot.

# Kiểu dữ liệu một "sự kiện" lấy từ graph, dùng làm bằng chứng cho câu trả lời.

if TYPE_CHECKING:
    # Bộ trích từ khóa bằng LLM (query_keywords.py import ngược lại file này).
    pass


# và các từ xuất hiện trong gần như mọi bài tóm tắt.
# Từ dừng tiếng Anh: mạo từ, giới từ, đại từ, từ để hỏi.
_ENGLISH_STOPWORDS = [
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "has",
    "have", "how", "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "their",
    "this", "to", "was", "were", "what", "which", "who", "why", "with", "about", "any", "all",
    "some", "these", "those",
]
# Từ có trong gần như mọi bài báo, nên không giúp phân biệt bài nào với bài nào.
_CORPUS_STOPWORDS = [
    "paper", "papers", "study", "studies", "research", "work", "works", "approach", "approaches",
    "method", "methods", "model", "models", "show", "shows", "using", "use", "used", "based",
    "new", "propose", "proposed",
]
# Từ tiếng Việt khi người dùng gõ không dấu (ví dụ "bai bao ve ..."), cũng là ASCII nên phải loại.
_VIETNAMESE_NO_TONE_STOPWORDS = [
    "ai", "bai", "bao", "cac", "cho", "co", "con", "gi", "hay", "khi", "la", "ma", "mot", "nao",
    "nhung", "ra", "sao", "theo", "tim", "toi", "trong", "va", "ve", "voi",
]
# Gộp 3 danh sách thành một frozenset để kiểm tra "từ này có phải từ dừng không" cho nhanh.
_STOPWORDS = frozenset(_ENGLISH_STOPWORDS + _CORPUS_STOPWORDS + _VIETNAMESE_NO_TONE_STOPWORDS)


# Tổng quan: một kết quả tìm kiếm cuối cùng = một bài báo + đoạn văn khớp nhất của bài đó,
# kèm thông tin từ graph và các điểm số dùng để xếp hạng.
# frozen=True: tạo xong thì không sửa được, tránh vô tình thay đổi kết quả.
@dataclass(frozen=True)
class HybridHit:
    paper_id: str  # ID bài báo trong graph.
    chunk_id: str  # ID của đoạn tóm tắt được chọn.
    title: str  # Tiêu đề bài báo.
    passage: str  # Nội dung đoạn văn, giữ nguyên văn để trích dẫn.
    year: int | None  # Năm xuất bản (có thể không có).
    url: str | None  # Link tới bài báo (có thể không có).
    venue: str | None  # Hội nghị hoặc tạp chí đăng bài (có thể không có).
    authors: list[str]  # Tối đa 3 tác giả đầu tiên.
    author_count: int  # Tổng số tác giả, để biết có cần ghi "và cộng sự" không.
    similarity: float  # Độ giống cosine giữa câu hỏi và đoạn văn, khoảng [-1, 1].
    keyword_coverage: float  # Tỷ lệ từ khóa của câu hỏi có trong tiêu đề + đoạn văn, khoảng [0, 1].
    fused_rank_score: float  # Điểm RRF đã chia cho điểm RRF lớn nhất, khoảng [0, 1].
    score: float  # Điểm tổng cuối cùng dùng để sắp xếp.
    sources: list[str] = field(default_factory=list)  # Đoạn này được index nào tìm ra: "vector", "fulltext".


def extract_keywords(question: str) -> list[str]:
    """Lấy các từ khóa viết bằng ASCII (thuật ngữ tiếng Anh, từ viết tắt, tên model).

    Bỏ qua từ tiếng Việt có dấu: tóm tắt viết bằng tiếng Anh, nên các từ này chỉ gây nhiễu
    cho full-text index. Việc khớp theo nghĩa là phần của tìm kiếm vector.

    Tổng quan: tách câu hỏi thành từng từ, giữ lại từ ASCII có ý nghĩa (dài từ 3 ký tự,
    hoặc là từ viết tắt viết hoa), bỏ từ dừng và bỏ từ trùng. Ví dụ "bài báo về BERT và
    question answering" -> ["BERT", "question", "answering"].
    """
    # Danh sách kết quả, giữ đúng thứ tự xuất hiện trong câu hỏi.
    keywords: list[str] = []
    # Tìm từng "từ": bắt đầu bằng chữ/số, sau đó có thể có chữ, số, "-", "+", "." (vd "GPT-4", "C++").
    for raw in re.findall(r"[\w][\w\-\+\.]*", question):
        # Bỏ dấu ".", "-", "+" thừa ở đầu/cuối từ (vd dấu chấm cuối câu).
        token = raw.strip(".-+")
        # Bỏ từ rỗng và từ có ký tự không phải ASCII (tiếng Việt có dấu).
        if not token or not token.isascii():
            continue
        # Từ viết tắt: toàn chữ hoa và dài ít nhất 2 ký tự (vd "QA", "NER").
        is_acronym = token.isupper() and len(token) >= 2
        # Bỏ từ quá ngắn (dưới 3 ký tự), trừ khi đó là từ viết tắt.
        if len(token) < 3 and not is_acronym:
            continue
        # Bỏ từ dừng (so sánh không phân biệt hoa thường).
        if token.casefold() in _STOPWORDS:
            continue
        # Chỉ thêm nếu từ này chưa có trong danh sách (không phân biệt hoa thường).
        if token.casefold() not in {k.casefold() for k in keywords}:
            keywords.append(token)
    # Trả về danh sách từ khóa đã lọc.
    return keywords


# Regex bắt mọi ký tự đặc biệt trong cú pháp truy vấn Lucene (full-text index của Neo4j dùng Lucene).
_LUCENE_SPECIAL = re.compile(r'([+\-!(){}\[\]^"~*?:\\/&|])')


def build_fulltext_query(keywords: list[str]) -> str | None:
    """Tạo truy vấn nối các từ khóa bằng OR. Mỗi từ khóa được escape rồi đặt trong dấu ngoặc kép,
    để nội dung người dùng nhập không thể thay đổi cú pháp truy vấn.

    Escape chặn ký tự đặc biệt (":", "(", "-"...). Dấu ngoặc kép chặn từ khóa toán tử của Lucene:
    câu "mô hình NOT dùng attention" giữ từ viết hoa "NOT"; không có ngoặc kép thì Lucene đọc
    "NOT OR attention" như toán tử và báo lỗi cú pháp.

    Tổng quan: ["BERT", "GPT-4"] -> '"BERT" OR "GPT\\-4"'. Không có từ khóa thì trả về None,
    khi đó bên gọi sẽ bỏ qua truy vấn full-text.
    """
    # Không có từ khóa nào thì không tạo truy vấn.
    if not keywords:
        return None
    # Thêm "\" trước mỗi ký tự đặc biệt (kể cả dấu ngoặc kép), rồi bọc từng từ khóa trong "...".
    escaped = (_LUCENE_SPECIAL.sub(r"\\\1", keyword) for keyword in keywords)
    return " OR ".join(f'"{term}"' for term in escaped)
