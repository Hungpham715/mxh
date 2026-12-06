"""One-retry JSON parser with a narrow deterministic fallback.

The LLM owns semantics (route/intent/entities). Two code-owned, deterministic layers sit on
top and never invent meaning:

1. `_normalize_route`: resolves *self-contradiction* in the model's own output. If the model
   emitted a concrete graph intent AND the entity mentions that intent needs (or an entity-free
   intent like network_top) yet also said route=clarify with nothing missing, the clarify label
   contradicts the rest of the same object, so we trust the concrete signal.
2. `reconcile_catalog_relation_cues`: resolves a small set of explicit natural-language
   relation contracts only after exact catalog entities and their arity are known.
3. `_rules_fallback`: a narrow net for *entity-free* routing only (conversation meta-questions,
   off-domain refusals, network-wide ranking). It never fabricates entities; entity-bearing
   questions the base model fails to extract stay failures and are reported honestly.
"""

from __future__ import annotations

import re
import unicodedata

from graphrag.models import IntentName

# Deterministic markers for entity-free routes. Kept intentionally narrow: these decide routing
# only when the LLM gave up (intent=unknown) or produced malformed JSON, never entity extraction.
CHAT_HISTORY_MARKERS = (
    "câu đầu tiên",
    "câu hỏi đầu",
    "tóm tắt hội thoại",
    "tóm tắt những gì tôi",
    "lịch sử hội thoại",
    "những gì tôi đã hỏi",
    "trước đó tôi",
    "tôi đã hỏi",
)
OUT_OF_SCOPE_MARKERS = (
    "đặt phòng",
    "thời tiết",
    "nấu",
    "bóng đá",
    "bài thơ",
    "cổ phiếu",
    "netflix",
    "chuyến bay",
    "tổng thống",
    "booking",
    "weather",
)
RANKING_MARKERS = ("xếp hạng", "top tác giả", "top author", "nhiều đồng tác giả nhất")

# Graph-relation vocabulary (diacritic-free). Used only to check a self-contradictory verify
# result: "clarify" means a graph question with a missing reference, so a question with no
# catalog name AND none of these words cannot be a graph lookup.
GRAPH_RELATION_MARKERS = (
    "bai bao",
    "tac gia",
    "dong tac gia",
    "chu de",
    "phuong phap",
    "bo du lieu",
    "bai toan",
    "trich dan",
    "venue",
    "hoi nghi",
    "cong bo",
    "cong trinh",
    "to chuc",
    "co quan",
    "cong su",
    "bai viet",
)


def mentions_graph_vocabulary(question: str) -> bool:
    normalized = grounding_form(question)
    return any(marker in normalized for marker in GRAPH_RELATION_MARKERS)

# Explicit quantity interrogatives. Same closed list as the ANSWER_MODE_SYSTEM prompt contract:
# when one of these appears verbatim, the answer shape is a code-owned "count" decision and the
# shape classifier is not consulted (Qwen 0.6B was observed answering "values" for "bao nhiêu").
QUANTITY_QUESTION_MARKERS = ("bao nhiêu", "số lượng", "how many", "number of")

INTENT_ENTITY_REQUIREMENTS: dict[IntentName, tuple[str, int]] = {
    IntentName.AUTHOR_PAPERS: ("Author", 1),
    IntentName.COAUTHORS: ("Author", 1),
    IntentName.SHARED_PAPERS: ("Author", 2),
    IntentName.AUTHOR_AFFILIATIONS: ("Author", 1),
    IntentName.COAUTHOR_AFFILIATIONS: ("Author", 1),
    IntentName.PAPER_AUTHORS: ("Paper", 1),
    IntentName.PAPER_SUMMARY: ("Paper", 1),
    IntentName.TOPIC_PAPERS: ("Topic", 1),
    IntentName.PAPER_VENUE: ("Paper", 1),
    IntentName.PAPER_CITATIONS: ("Paper", 1),
    IntentName.ORG_COLLABORATIONS: ("Institution", 1),
    IntentName.AUTHOR_PATH: ("Author", 2),
    IntentName.PAPER_METHODS: ("Paper", 1),
    IntentName.METHOD_PAPERS: ("Method", 1),
    IntentName.PAPER_DATASETS: ("Paper", 1),
    IntentName.DATASET_PAPERS: ("Dataset", 1),
    IntentName.PAPER_TASKS: ("Paper", 1),
    IntentName.TASK_PAPERS: ("Task", 1),
}

INTENT_DESCRIPTIONS: dict[IntentName, str] = {
    IntentName.AUTHOR_PAPERS: (
        "các bài báo/công bố do một tác giả viết; vẫn chọn intent này khi câu hỏi yêu cầu "
        "danh sách bài kèm cơ quan/affiliation"
    ),
    IntentName.COAUTHORS: "những người đồng tác giả của một tác giả",
    IntentName.SHARED_PAPERS: (
        "chỉ các bài báo trực tiếp có cả hai tác giả; không dùng cho quan hệ gián tiếp, "
        "cầu nối, hoặc câu hỏi qua ai"
    ),
    IntentName.AUTHOR_AFFILIATIONS: (
        "chỉ cơ quan/tổ chức của chính tác giả được nêu, không phải cơ quan của cộng sự và "
        "không phải hồ sơ gồm cả danh sách bài"
    ),
    IntentName.COAUTHOR_AFFILIATIONS: ("cơ quan của những người đã cộng tác/viết bài cùng tác giả được nêu"),
    IntentName.PAPER_AUTHORS: "danh sách tác giả đã viết một bài báo",
    IntentName.PAPER_SUMMARY: "nội dung, vấn đề, đóng góp hoặc tóm tắt của một bài báo",
    IntentName.TOPIC_PAPERS: "các bài báo thuộc một chủ đề",
    IntentName.PAPER_VENUE: "venue nơi một bài báo xuất hiện",
    IntentName.PAPER_CITATIONS: "trích dẫn đi/đến của một bài báo",
    IntentName.ORG_COLLABORATIONS: "các tổ chức khác hợp tác với một tổ chức",
    IntentName.AUTHOR_PATH: (
        "chuỗi tác giả ngắn nhất nối hai tác giả qua một hoặc nhiều cạnh; dùng cho quan hệ "
        "gián tiếp, cầu nối, nối qua ai, liên hệ qua ai"
    ),
    IntentName.NETWORK_TOP: "network-wide author ranking without a named entity",
    IntentName.PAPER_METHODS: "các phương pháp được trích xuất từ một bài báo",
    IntentName.METHOD_PAPERS: "các bài báo sử dụng một phương pháp",
    IntentName.PAPER_DATASETS: "các bộ dữ liệu đánh giá được trích xuất từ một bài báo",
    IntentName.DATASET_PAPERS: "các bài báo được đánh giá trên một bộ dữ liệu",
    IntentName.PAPER_TASKS: "các bài toán nghiên cứu được trích xuất từ một bài báo",
    IntentName.TASK_PAPERS: "các bài báo giải quyết một bài toán nghiên cứu",
    IntentName.METHOD_TRENDS: "xếp hạng phương pháp theo số bài báo, có thể lọc theo năm",
    IntentName.UNKNOWN: "unsupported or unclear graph request",
}

ENTITY_FREE_INTENTS = {IntentName.NETWORK_TOP, IntentName.METHOD_TRENDS}


def grounding_form(value: str) -> str:
    """Diacritic-/case-insensitive text used to check that a mention is a verbatim input span."""
    # Unicode decomposition removes Vietnamese tone marks but does not transliterate đ/Đ;
    # without this explicit mapping, phrases such as "được nối" become "uoc noi" and lose
    # their first consonant during the ASCII-only cleanup below.
    decomposed = unicodedata.normalize("NFKD", value.replace("đ", "d").replace("Đ", "D"))
    without_accents = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", without_accents.casefold()).strip()
