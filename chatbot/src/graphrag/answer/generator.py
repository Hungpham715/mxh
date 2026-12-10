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

from graphrag.answer.base import (
    COUNT_NOUNS,
    LLM_PATH_MAX_VALUE_CHARS,
    LLM_PATH_MAX_VALUES,
    LLM_PATH_WRAPPER_BUDGET,
    GroundedAnswer,
    _normalize_for_check,
)
from graphrag.answer.composition import CompositionMixin
from graphrag.llm.base import LLMProvider
from graphrag.llm.prompts import ANSWER_SYSTEM, HISTORY_SYSTEM, build_answer_user, build_history_user
from graphrag.models import GraphFact


class GroundedAnswerGenerator(CompositionMixin):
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
                    "Câu hỏi này nằm ngoài phạm vi dữ liệu nghiên cứu NLP hiện có. "
                    "Bạn có thể hỏi về tác giả, bài báo, tổ chức, chủ đề, phương pháp hoặc bộ dữ liệu."
                )
            return GroundedAnswer(
                "Tôi chưa tìm thấy kết quả phù hợp. Bạn có thể thử tên tác giả hoặc tiêu đề bài báo đầy đủ."
            )

        values = self.canonical_values(facts)
        if requested_fields and "count" in requested_fields:
            noun = self._count_noun(facts)
            count = len(values)
            amount = f"ít nhất {count}" if truncated or status == "partial" else str(count)
            return GroundedAnswer(
                f"Có {amount} {noun}.",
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
        if truncated or status == "partial":
            return None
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
        if re.search(
            r"lưu ý|trích tự động từ abstract|có thể thiếu|dạ, em xin trả lời câu này"
            r"|mình cần em nói rõ thêm|nguồn bằng chứng",
            text.casefold(),
        ):
            return None
        if len(values) > 3 and not re.search(r"(?m)^\s*1[.)]\s", text):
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
