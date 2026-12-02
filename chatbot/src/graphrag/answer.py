"""Grounded answer generation; citations and answer values stay outside model control.

Two answer paths, both natural Vietnamese:
1. Short answers (<= 8 values): the LLM composes prose guided by few-shot examples in
   ANSWER_SYSTEM. The server accepts it only when every canonical value appears verbatim
   and the prose stays within a small wrapper budget; otherwise it falls back to path 2.
2. Deterministic composition: server-owned sentence templates embed the exact Cypher-derived
   values. Used for long lists (where a 0.6B model cannot reliably copy every value) and as
   the fallback for path 1. No model invention is possible on this path.

`GroundedAnswer.values` is the canonical value list embedded in the text. Evaluation scores
factual content on these values, independent of the natural-language wrapper.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from graphrag.llm.base import LLMProvider
from graphrag.llm.prompts import ANSWER_SYSTEM, HISTORY_SYSTEM, build_answer_user, build_history_user
from graphrag.models import GraphFact

# Beyond this size the LLM path is skipped entirely: copying dozens of long paper titles
# verbatim is not reliable for a 0.6B model, and the deterministic composer is exact.
LLM_PATH_MAX_VALUES = 8
LLM_PATH_MAX_VALUE_CHARS = 700
# Extra characters allowed around the copied values (greeting, subject phrase, punctuation).
LLM_PATH_WRAPPER_BUDGET = 300
# Value sets up to this size stay inline in one sentence; larger ones become numbered lines.
LIST_INLINE_LIMIT = 8
LIST_CLOSING = "Mình cần em nói rõ thêm về mục nào thì cứ hỏi em nhé."

COUNT_NOUNS = {
    "AUTHORED": "bài báo",
    "COAUTHORED_WITH": "đồng tác giả",
    "SHARED_PAPER_WITH": "bài viết chung",
    "AFFILIATED_WITH_ON_PAPER": "cơ quan được ghi nhận",
    "COAUTHOR_AFFILIATION_ON_SHARED_PAPER": "cơ quan của cộng sự",
    "HAS_LABELLED_PAPER": "bài báo",
    "USES_METHOD": "phương pháp",
    "EVALUATED_ON": "bộ dữ liệu",
    "ADDRESSES_TASK": "bài toán",
    "ORG_COAUTHORED_WITH": "tổ chức hợp tác",
}


@dataclass(frozen=True)
class GroundedAnswer:
    text: str
    values: list[str] = field(default_factory=list)


def _normalize_for_check(text: str) -> str:
    return re.sub(r"\s+", " ", text).casefold().strip()


def compose_grounded_answer(
    facts: list[GraphFact],
    subject_name: str | None = None,
    truncated: bool = False,
    status: str = "answered",
) -> GroundedAnswer:
    """Deterministic natural answer from verified facts (no LLM).

    Shared by the runtime fallback, the SFT builder, and the dataset builder so training
    targets, expected labels, and runtime answers use one composition contract.
    """
    values = GroundedAnswerGenerator.canonical_values(facts)
    text = GroundedAnswerGenerator.compose_natural(facts, values, subject_name, truncated, status)
    return GroundedAnswer(text, values=values)


class GroundedAnswerGenerator:
    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    async def generate(
        self,
        question: str,
        facts: list[GraphFact],
        status: str,
        truncated: bool = False,
        requested_fields: list[str] | None = None,
        subject_name: str | None = None,
    ) -> GroundedAnswer:
        if not facts:
            if status == "out_of_scope":
                return GroundedAnswer(
                    "Dạ, câu hỏi này nằm ngoài phạm vi mạng tác giả, bài báo, tổ chức, chủ đề, "
                    "venue, trích dẫn và dữ liệu làm giàu NLP mà em có thể tra cứu. Em có thể giúp "
                    "mình tra cứu tác giả, bài báo, đồng tác giả, tổ chức, chủ đề, phương pháp, "
                    "bộ dữ liệu và bài toán trong giai đoạn 2023–2025 ạ."
                )
            return GroundedAnswer(
                "Dạ, em không tìm thấy dữ liệu phù hợp với câu hỏi này trong mạng nghiên cứu "
                "NLP được lấy mẫu. Mình thử lại với tên tác giả hoặc tiêu đề bài báo đầy đủ nhé."
            )

        values = self.canonical_values(facts)
        if requested_fields and "count" in requested_fields:
            noun = self._count_noun(facts)
            count = len(values)
            return GroundedAnswer(
                f"Dạ, em xin trả lời câu này: có tất cả {count} {noun}.",
                values=[str(count)],
            )

        if status in {"answered", "partial"} and values:
            llm_text = await self._try_llm_answer(question, facts, status, truncated, values)
            if llm_text is not None:
                return GroundedAnswer(llm_text, values=values)
            text = self.compose_natural(facts, values, subject_name, truncated, status)
            return GroundedAnswer(text, values=values)

        # not_found / other statuses with facts present: keep the model prose, no value contract.
        response = await self.provider.generate(
            [
                {"role": "system", "content": ANSWER_SYSTEM},
                {
                    "role": "user",
                    "content": build_answer_user(
                        question, status, [fact.model_dump(mode="json") for fact in facts],
                        truncated=truncated, shown_count=len(facts),
                    ),
                },
            ],
            temperature=0,
            max_tokens=256,
            json_mode=False,
        )
        return GroundedAnswer(response.content.strip(), values=values)

    async def _try_llm_answer(
        self,
        question: str,
        facts: list[GraphFact],
        status: str,
        truncated: bool,
        values: list[str],
    ) -> str | None:
        """Few-shot LLM composition, accepted only when every value is copied verbatim."""
        # Copying the cited title does not verify a model-generated cardinality (observed:
        # "two papers" with one actual citation). Use the exact server composer here.
        if {fact.predicate for fact in facts} <= {"CITES_IN_CORPUS", "CITED_BY_IN_CORPUS"}:
            return None
        value_chars = sum(len(value) for value in values)
        if len(values) > LLM_PATH_MAX_VALUES or value_chars > LLM_PATH_MAX_VALUE_CHARS:
            return None
        response = await self.provider.generate(
            [
                {"role": "system", "content": ANSWER_SYSTEM},
                {
                    "role": "user",
                    "content": build_answer_user(
                        question, status, [fact.model_dump(mode="json") for fact in facts],
                        truncated=truncated, shown_count=len(values),
                    ),
                },
            ],
            temperature=0,
            max_tokens=512,
            json_mode=False,
        )
        text = response.content.strip()
        if not text or len(text) > value_chars + LLM_PATH_WRAPPER_BUDGET:
            return None
        normalized_text = _normalize_for_check(text)
        for value in values:
            if _normalize_for_check(value) not in normalized_text:
                return None
        return text

    @staticmethod
    def _count_noun(facts: list[GraphFact]) -> str:
        predicates = {fact.predicate for fact in facts}
        if len(predicates) == 1:
            return COUNT_NOUNS.get(next(iter(predicates)), "kết quả")
        return "kết quả"

    @staticmethod
    def _fact_values(fact: GraphFact) -> list[str]:
        """Answer values carried by one normalized fact, without model invention."""
        if isinstance(fact.value, dict):
            if fact.predicate == "PAPER_ABSTRACT":
                abstract = fact.value.get("abstract")
                return [str(abstract)] if abstract else []
            if fact.predicate == "COAUTHOR_PATH":
                names = fact.value.get("author_names")
                if isinstance(names, list) and names:
                    ordered = [str(name) for name in names]
                    # Coauthor edges are undirected: the same connection answers the question
                    # from either endpoint. Canonicalize orientation by endpoint name so a
                    # reversed traversal of the identical path compares equal; the intermediate
                    # bridge names must still match exactly.
                    if ordered[0].casefold() > ordered[-1].casefold():
                        ordered = list(reversed(ordered))
                    return [" → ".join(ordered)]
            if fact.predicate == "RANKED_METHOD_BY_PAPER_COUNT":
                name = fact.value.get("name")
                count = fact.value.get("metric_value")
                if name is not None and count is not None:
                    return [f"{name} ({count} bài)"]
            if fact.value.get("name") is not None:
                return [str(fact.value["name"])]
            return []
        if fact.value is not None:
            return [str(fact.value)]
        return []

    @classmethod
    def canonical_values(cls, facts: list[GraphFact]) -> list[str]:
        """Ordered, case-insensitively deduplicated answer values from executed Cypher facts."""
        values: list[str] = []
        seen: set[str] = set()
        for fact in facts:
            for raw in cls._fact_values(fact):
                value = raw.strip()
                key = value.casefold()
                if value and key not in seen:
                    seen.add(key)
                    values.append(value)
        return values

    @classmethod
    def _values_by_predicate(cls, facts: list[GraphFact]) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        seen: set[str] = set()
        for fact in facts:
            bucket = grouped.setdefault(fact.predicate, [])
            for raw in cls._fact_values(fact):
                value = raw.strip()
                key = value.casefold()
                if value and key not in seen:
                    seen.add(key)
                    bucket.append(value)
        return grouped

    @classmethod
    def compose_natural(
        cls,
        facts: list[GraphFact],
        values: list[str],
        subject_name: str | None,
        truncated: bool,
        status: str,
    ) -> str:
        """Deterministic natural-Vietnamese composition; every value is embedded verbatim.

        Short value sets are woven into one sentence; long lists become numbered lines after
        a natural intro, followed by a conversational closing instead of a dry fact dump.
        """
        grouped = cls._values_by_predicate(facts)
        predicates = set(grouped)
        subject = subject_name or "tác giả bạn hỏi"
        rendered = cls._render_values(values)
        count = len(values)

        if "PAPER_ABSTRACT" in predicates:
            abstract = grouped["PAPER_ABSTRACT"][0]
            title = next((fact.title for fact in facts if fact.predicate == "PAPER_ABSTRACT"), None)
            body = f"theo tóm tắt gốc của bài “{title or 'bài báo bạn hỏi'}”: {abstract}"
            for predicate, label in (
                ("USES_METHOD", "Phương pháp được trích xuất"),
                ("EVALUATED_ON", "Bộ dữ liệu được trích xuất"),
                ("ADDRESSES_TASK", "Bài toán được trích xuất"),
            ):
                if grouped.get(predicate):
                    body += f"\n\n{label}:" + cls._render_values(grouped[predicate])
        elif "COAUTHOR_PATH" in predicates:
            paths = grouped["COAUTHOR_PATH"]
            body = (
                "hai tác giả này có liên hệ gián tiếp với nhau ạ — chuỗi đồng tác giả ngắn nhất là "
                + "; ".join(paths)
            )
        elif predicates == {"AUTHORED"}:
            body = f"trong khoảng 2023–2025, {subject} có {count} bài báo được ghi nhận ạ:{rendered}"
        elif "AUTHORED" in predicates and "AFFILIATED_WITH_ON_PAPER" in predicates:
            papers = grouped["AUTHORED"]
            institutions = grouped["AFFILIATED_WITH_ON_PAPER"]
            separator = "" if len(papers) > LIST_INLINE_LIMIT else ". "
            body = (
                f"trong khoảng 2023–2025, {subject} có {len(papers)} bài báo được ghi nhận ạ:"
                + cls._render_values(papers)
                + separator + "Về cơ quan, những bài này ghi nhận " + subject + " thuộc:"
                + cls._render_values(institutions)
            )
        elif predicates == {"AFFILIATED_WITH_ON_PAPER"}:
            body = f"theo các bài báo, cơ quan của {subject} được ghi nhận gồm ạ:{rendered}"
        elif "COAUTHOR_AFFILIATION_ON_SHARED_PAPER" in predicates:
            body = (
                f"các cộng sự từng viết bài cùng {subject} thuộc những cơ quan sau ạ "
                f"(ghi nhận trên chính bài viết chung):{rendered}"
            )
        elif predicates == {"COAUTHORED_WITH"}:
            body = f"{subject} từng viết bài cùng {count} tác giả ạ:{rendered}"
        elif predicates == {"SHARED_PAPER_WITH"}:
            body = f"hai tác giả bạn hỏi có {count} bài viết chung ạ:{rendered}"
        elif predicates <= {"FIRST_AUTHOR_OF", "OTHER_AUTHOR_OF"}:
            body = f"bài báo bạn hỏi do {count} tác giả viết ạ:{rendered}"
        elif predicates == {"APPEARS_IN"}:
            body = "bài báo bạn hỏi xuất hiện ở venue là" + rendered
        elif predicates <= {"CITES_IN_CORPUS", "CITED_BY_IN_CORPUS"}:
            body = f"các bài báo có liên quan trích dẫn với bài bạn hỏi gồm {count} bài ạ:{rendered}"
        elif predicates == {"HAS_LABELLED_PAPER"}:
            body = f"chủ đề bạn hỏi có {count} bài báo được ghi nhận ạ:{rendered}"
        elif predicates == {"USES_METHOD"}:
            body = f"bài báo bạn hỏi nhắc đến {count} phương pháp ạ (trích xuất từ tóm tắt):{rendered}"
        elif predicates == {"EVALUATED_ON"}:
            body = (
                f"bài báo bạn hỏi được đánh giá trên {count} bộ dữ liệu ạ "
                f"(trích xuất từ tóm tắt):{rendered}"
            )
        elif predicates == {"ADDRESSES_TASK"}:
            body = f"bài báo bạn hỏi giải quyết {count} bài toán ạ (trích xuất từ tóm tắt):{rendered}"
        elif predicates == {"METHOD_USED_BY_PAPER"}:
            body = f"có {count} bài báo sử dụng phương pháp bạn hỏi ạ:{rendered}"
        elif predicates == {"DATASET_USED_BY_PAPER"}:
            body = f"có {count} bài báo được đánh giá trên bộ dữ liệu bạn hỏi ạ:{rendered}"
        elif predicates == {"TASK_ADDRESSED_BY_PAPER"}:
            body = f"có {count} bài báo giải quyết bài toán bạn hỏi ạ:{rendered}"
        elif predicates <= {"RANKED_BY_COAUTHOR_COUNT", "RANKED_METHOD_BY_PAPER_COUNT"}:
            body = f"xếp hạng ghi nhận được như sau ạ:{rendered}"
        elif predicates == {"ORG_COAUTHORED_WITH"}:
            body = f"tổ chức bạn hỏi hợp tác với {count} tổ chức khác ạ:{rendered}"
        else:
            body = f"kết quả ghi nhận được gồm ạ:{rendered}"

        text = "Dạ, em xin trả lời câu này: " + body
        if cls._has_long_list(grouped):
            # A long list may be followed by a short inline sentence (profile institutions);
            # close that sentence before the conversational closing paragraph.
            if text.endswith("\n\n"):
                text += LIST_CLOSING
            else:
                text += ".\n\n" + LIST_CLOSING
        else:
            text += "."
        if truncated:
            text += " Lưu ý: kết quả bị giới hạn, vẫn còn dữ liệu chưa được hiển thị hết."
        elif status == "partial":
            text += " Lưu ý: kết quả có thể chưa đầy đủ."
        return text

    @staticmethod
    def _render_values(values: list[str]) -> str:
        """Inline semicolons for short sets; a Markdown numbered list for long ones.

        The blank lines around the list keep Markdown renderers (the UI uses ReactMarkdown)
        from absorbing surrounding sentences into the list items.
        """
        if len(values) <= LIST_INLINE_LIMIT:
            return " " + "; ".join(values)
        lines = [f"{index}. {value}" for index, value in enumerate(values, start=1)]
        return "\n\n" + "\n".join(lines) + "\n\n"

    @staticmethod
    def _has_long_list(grouped: dict[str, list[str]]) -> bool:
        return any(len(group) > LIST_INLINE_LIMIT for group in grouped.values())

    async def generate_from_history(self, question: str, history: list[dict[str, str]]) -> str:
        """Answer a conversation meta-question strictly from the provided history."""
        if not history:
            return "Hiện chưa có lượt hội thoại nào trước câu hỏi này, nên tôi không có gì để tóm tắt."
        response = await self.provider.generate(
            [
                {"role": "system", "content": HISTORY_SYSTEM},
                {"role": "user", "content": build_history_user(question, history)},
            ],
            temperature=0,
            max_tokens=500,
            json_mode=False,
        )
        answer = response.content.strip()
        # If a weak model merely echoes the current meta-question, it did not use HISTORY.
        # Recover the earliest validated user turn directly from the same server-owned history.
        normalized_answer = re.sub(r"[\s?.!]+$", "", answer.casefold()).strip()
        normalized_question = re.sub(r"[\s?.!]+$", "", question.casefold()).strip()
        if normalized_answer == normalized_question:
            first_user = next(
                (str(item["content"]) for item in history if item.get("role") == "user"),
                None,
            )
            if first_user:
                return first_user
        return answer
