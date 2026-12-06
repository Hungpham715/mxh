"""Deterministic responders for the non-parse TASK prompts.

Mixin for FakeLLMProvider: query keywords, requested fields, route
re-verification, history answers, summaries, and evidence answers.

Child module of the fake package, split from the former fake.py so that no file
exceeds the project 300-line-per-file limit. All moved code is verbatim.
"""

from __future__ import annotations

import json
import re


class _RespondingMixin:
    # Small fixed Vietnamese -> English glossary for the fake fixture corpus. It only lets the
    # fake demo show what TASK=QUERY_KEYWORDS does; the real model translates freely.
    FAKE_KEYWORD_GLOSSARY = {
        "dịch máy": ("machine translation", "translation"),
        "an toàn": ("safety", "safe language models"),
        "trả lời câu hỏi": ("question answering", "grounded question answering"),
        "phân tích cú pháp": ("parsing", "parsing"),
    }

    @classmethod
    def _query_keywords(cls, user: str) -> dict[str, list[str]]:
        question = user.removeprefix("QUESTION:\n").casefold()
        high_level: list[str] = []
        low_level: list[str] = []
        for vietnamese_term, (theme, term) in cls.FAKE_KEYWORD_GLOSSARY.items():
            if vietnamese_term in question:
                high_level.append(theme)
                low_level.append(term)
        return {"high_level_keywords": high_level, "low_level_keywords": low_level}

    @staticmethod
    def _requested_fields(user: str) -> dict[str, list[str]]:
        normalized = user.casefold()
        fields = ["affiliations"] if "tổng quan" in normalized or "overview" in normalized else []
        return {"fields": fields}

    def _verify_route(self, user: str) -> dict[str, str]:
        try:
            question = str(json.loads(user).get("question", ""))
        except (json.JSONDecodeError, AttributeError):
            question = ""
        normalized = question.casefold()
        arithmetic = bool(re.search(r"\b\d+\s*(?:cộng|trừ|nhân|chia|[+*/-])\s*\d+\b", normalized))
        if self._is_out_of_scope(normalized) or arithmetic:
            return {"route": "out_of_scope"}
        if self._has_pronoun_reference(normalized):
            return {"route": "clarify"}
        return {"route": "graph_qa"}

    @staticmethod
    def _history_answer(user: str) -> str:
        marker = "HISTORY:"
        if marker not in user:
            return "Không có lịch sử hội thoại để trả lời."
        raw = user.split(marker, 1)[1].split("QUESTION:", 1)[0].strip()
        try:
            history = json.loads(raw)
        except json.JSONDecodeError:
            history = []
        user_turns = [str(item.get("content", "")) for item in history if item.get("role") == "user"]
        # Memory notes (rolling summary, long-term facts) arrive as "["-prefixed assistant turns.
        memory_notes = [
            str(item.get("content", ""))
            for item in history
            if item.get("role") == "assistant" and str(item.get("content", "")).startswith("[")
        ]
        if not user_turns and not memory_notes:
            return "Hiện chưa có câu hỏi nào trước đó trong hội thoại này."
        lines = [f"- {note}" for note in memory_notes] + [f"- {turn}" for turn in user_turns]
        listing = "\n".join(lines)
        return f"Theo lịch sử hội thoại, bạn đã hỏi:\n{listing}"

    @staticmethod
    def _summary(user: str) -> str:
        """Deterministic summary: previous summary + the user's questions, names kept verbatim."""
        previous = ""
        messages: list[dict[str, str]] = []
        if "MESSAGES:" in user:
            head, raw = user.split("MESSAGES:", 1)
            previous = head.replace("PREVIOUS_SUMMARY:", "", 1).strip()
            try:
                parsed = json.loads(raw.strip())
                if isinstance(parsed, list):
                    messages = [item for item in parsed if isinstance(item, dict)]
            except json.JSONDecodeError:
                messages = []
        questions = [str(item.get("content", "")) for item in messages if item.get("role") == "user"]
        parts = [previous] if previous else []
        if questions:
            parts.append("Người dùng đã hỏi: " + " | ".join(questions) + ".")
        return " ".join(parts)

    @staticmethod
    def _answer(user: str) -> str:
        marker = "VERIFIED_FACTS:"
        facts_text = user.split(marker, 1)[-1].strip()
        truncated = "RESULTS_TRUNCATED:true" in user
        try:
            facts = json.loads(facts_text)
        except json.JSONDecodeError:
            return "Không thể định dạng câu trả lời từ bằng chứng đã xác minh."
        if not facts:
            return "Không tìm thấy dữ liệu phù hợp trong corpus NLP được lấy mẫu."

        statements: list[str] = []
        for fact in facts[:12]:
            value = fact.get("value")
            predicate = fact.get("predicate", "liên quan")
            subject = fact.get("subject_id", "thực thể")
            if isinstance(value, dict):
                display = value.get("name") or value.get("title") or value.get("metric_value") or value
            else:
                display = value or fact.get("object_id")
            statements.append(f"{subject} — {predicate}: {display}")
        answer = "Theo corpus NLP 2023–2025 được lấy mẫu:\n- " + "\n- ".join(statements)
        if truncated:
            answer += "\n(Lưu ý: kết quả bị giới hạn, vẫn còn dữ liệu chưa hiển thị.)"
        return answer
