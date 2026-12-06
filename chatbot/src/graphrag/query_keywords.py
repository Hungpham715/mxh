"""Trích từ khóa 2 tầng (high/low-level) cho hybrid search, theo kiểu LightRAG.

Kỹ thuật lấy từ prompt `KEYWORDS_EXTRACTION` của GraphRAG-Bench (QueryPrompt.py).
Xem lý do và thiết kế trong docs/PROMPT_ENGINEERING_PLAN.md, mục 4.

Vấn đề cần giải quyết: tóm tắt bài báo viết bằng tiếng Anh, còn câu hỏi thường viết bằng
tiếng Việt. Luật `extract_keywords()` chỉ giữ từ ASCII, nên câu tiếng Việt thuần cho 0 từ khóa
và full-text index bị bỏ qua. LLM dịch ý chính của câu hỏi thành thuật ngữ tiếng Anh.

Quy tắc an toàn (lựa chọn riêng của project):
1. Từ khóa của luật luôn giữ và đứng trước. LLM chỉ thêm từ khóa.
2. Mỗi từ khóa LLM phải qua `is_valid_llm_keyword()`; từ khóa sai bị bỏ.
3. LLM lỗi hoặc trả JSON sai: chỉ dùng từ khóa của luật và ghi lý do vào `source`.
4. Từ khóa chỉ đổi thứ hạng ứng viên. Chúng không bao giờ xuất hiện trong câu trả lời.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from graphrag.hybrid import extract_keywords
from graphrag.llm.base import LLMProvider
from graphrag.llm.prompts import KEYWORDS_SYSTEM, build_keywords_user

# Tổng số từ khóa tối đa sau khi gộp. Nhiều hơn làm truy vấn full-text quá rộng
# và làm loãng điểm "tỷ lệ từ khóa khớp" khi xếp hạng lại.
MAX_KEYWORDS = 8
# Giới hạn cho một từ khóa do LLM tạo ra.
MIN_KEYWORD_CHARS = 2
MAX_KEYWORD_CHARS = 60
MAX_KEYWORD_WORDS = 4
# Số token tối đa cho câu trả lời JSON của LLM (2 danh sách ngắn).
KEYWORDS_MAX_TOKENS = 160

# Từ quá chung chung: đứng một mình thì khớp gần như mọi bài tóm tắt.
# Thêm tên 2 key của schema: model nhỏ đôi khi viết nhầm tên key vào trong danh sách.
GENERIC_KEYWORDS = {
    "paper", "papers", "study", "studies", "research", "work", "model", "models",
    "method", "methods", "approach", "approaches", "nlp", "natural language processing",
    "high_level_keywords", "low_level_keywords",
}

# Giá trị của `QueryKeywords.source`, ghi vào trace để biết từ khóa đến từ đâu.
SOURCE_RULE = "rule"  # Không gọi LLM (tính năng đang tắt).
SOURCE_LLM = "llm"  # LLM đã thêm ít nhất một từ khóa hợp lệ.
SOURCE_LLM_EMPTY = "llm_empty"  # LLM trả lời đúng định dạng nhưng không có từ khóa hợp lệ.
SOURCE_RULE_ONLY_PREFIX = "rule_only:"  # LLM lỗi; phần sau dấu ":" là tên lỗi.


@dataclass(frozen=True)
class QueryKeywords:
    keywords: list[str]  # Danh sách cuối cùng dùng cho full-text và xếp hạng lại.
    source: str  # Một trong các giá trị SOURCE_* ở trên.


def is_valid_llm_keyword(keyword: object) -> bool:
    """Kiểm tra một từ khóa do LLM tạo ra.

    Tổng quan: phải là chuỗi ASCII (tóm tắt viết bằng tiếng Anh), dài vừa phải,
    tối đa 4 từ, và không phải từ chung chung như "paper" hay "model".
    """
    if not isinstance(keyword, str):
        return False
    text = keyword.strip()
    if len(text) < MIN_KEYWORD_CHARS or len(text) > MAX_KEYWORD_CHARS:
        return False
    if not text.isascii():
        return False
    if not any(char.isalnum() for char in text):
        return False
    if len(text.split()) > MAX_KEYWORD_WORDS:
        return False
    return text.casefold() not in GENERIC_KEYWORDS


def parse_llm_keywords(content: str) -> list[str]:
    """Đọc JSON của LLM và trả về các từ khóa hợp lệ: low-level trước, high-level sau.

    Low-level (thuật ngữ cụ thể) đứng trước vì chúng phân biệt bài báo tốt hơn chủ đề rộng.
    JSON sai định dạng thì ném ValueError để bên gọi ghi lý do vào trace.
    """
    payload = json.loads(content)
    if not isinstance(payload, dict):
        raise ValueError("keywords payload is not a JSON object")

    keywords: list[str] = []
    for key in ("low_level_keywords", "high_level_keywords"):
        values = payload.get(key, [])
        if not isinstance(values, list):
            raise ValueError(f"{key} is not a list")
        for value in values:
            if is_valid_llm_keyword(value):
                keywords.append(value.strip())
    return keywords


def merge_keywords(rule_keywords: list[str], llm_keywords: list[str]) -> list[str]:
    """Gộp 2 danh sách: giữ mọi từ khóa của luật (như trước), rồi thêm từ khóa LLM chưa có.

    Từ khóa LLM chỉ được thêm khi tổng số còn dưới MAX_KEYWORDS. So trùng không phân biệt
    hoa thường. Từ khóa của luật không bao giờ bị cắt, để hành vi cũ không đổi.
    """
    merged = list(rule_keywords)
    seen = {keyword.casefold() for keyword in rule_keywords}
    for keyword in llm_keywords:
        if len(merged) >= MAX_KEYWORDS:
            break
        folded = keyword.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        merged.append(keyword)
    return merged


class QueryKeywordExtractor:
    """Gọi LLM với TASK=QUERY_KEYWORDS rồi gộp với từ khóa của luật ASCII."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    async def extract(self, question: str) -> QueryKeywords:
        rule_keywords = extract_keywords(question)
        try:
            response = await self.provider.generate(
                [
                    {"role": "system", "content": KEYWORDS_SYSTEM},
                    {"role": "user", "content": build_keywords_user(question)},
                ],
                temperature=0,
                max_tokens=KEYWORDS_MAX_TOKENS,
                json_mode=True,
            )
            llm_keywords = parse_llm_keywords(response.content)
        except Exception as error:  # noqa: BLE001 - lỗi được ghi vào trace qua `source`.
            # Không thay bằng dữ liệu giả: vẫn tìm bằng từ khóa của luật như trước khi có tính năng này.
            return QueryKeywords(rule_keywords, SOURCE_RULE_ONLY_PREFIX + type(error).__name__)

        merged = merge_keywords(rule_keywords, llm_keywords)
        if len(merged) == len(rule_keywords):
            return QueryKeywords(merged, SOURCE_LLM_EMPTY)
        return QueryKeywords(merged, SOURCE_LLM)
