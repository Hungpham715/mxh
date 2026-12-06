"""Parse and routing heuristics of the fake provider.

Mixin for FakeLLMProvider: these methods decide route, intent, entities, and
filters for the deterministic fixture corpus.

Child module of the fake package, split from the former fake.py so that no file
exceeds the project 300-line-per-file limit. All moved code is verbatim.
"""

from __future__ import annotations

import json
import re


class _RoutingMixin:
    def _parse(self, text: str) -> dict[str, object]:
        history, question = self._split_history_question(text)
        normalized = question.casefold()
        base = {
            "filters": {
                "year_from": None,
                "year_to": None,
                "topic_id": None,
                "citation_direction": "both",
            },
            "requested_fields": [],
            "missing_fields": [],
            "history_refs": [],
            "parse_source": "llm",
        }

        if self._is_history_question(normalized):
            return {
                **base,
                "route": "chat_history",
                "intent": "unknown",
                "entities": [],
                "unsupported": False,
            }
        if self._is_out_of_scope(normalized):
            return {**base, "route": "out_of_scope", "intent": "unknown", "entities": [], "unsupported": True}

        intent = self._detect_intent(normalized)
        if intent == "unknown" and "là gì" in normalized and any(
            label == "Paper" and name.casefold() in normalized
            for name, label, _ in self._known_entities()
        ):
            intent = "paper_summary"
        years = [int(year) for year in re.findall(r"\b(20\d{2})\b", question)]
        base["filters"] = {
            **base["filters"],
            "year_from": min(years) if years else None,
            "year_to": max(years) if years else None,
        }
        requested_fields: list[str] = []
        if "tổng quan" in normalized or "overview" in normalized:
            requested_fields = ["papers", "affiliations"]
        base["requested_fields"] = requested_fields

        direction = "both"
        if "trích dẫn bởi" in normalized or "citing" in normalized:
            direction = "incoming"
        elif "trích dẫn" in normalized or "cites" in normalized:
            direction = "outgoing"
        base["filters"] = {**base["filters"], "citation_direction": direction}

        entities = self._extract_entities(question, intent)
        if not entities and self._has_pronoun_reference(normalized):
            resolved = self._resolve_from_history(history)
            if resolved is not None:
                entities = [resolved]
                base["history_refs"] = [resolved["text"]]
            elif intent != "network_top":
                return {
                    **base,
                    "route": "clarify",
                    "intent": intent,
                    "entities": [],
                    "missing_fields": ["author_reference"],
                    "unsupported": False,
                }

        return {
            **base,
            "route": "graph_qa",
            "intent": intent,
            "entities": entities,
            "unsupported": intent == "unknown",
        }

    @staticmethod
    def _split_history_question(text: str) -> tuple[list[dict[str, str]], str]:
        history: list[dict[str, str]] = []
        question = text
        if "QUESTION:" in text:
            history_part, question = text.split("QUESTION:", 1)
            question = question.strip()
            if "HISTORY:" in history_part:
                raw = history_part.split("HISTORY:", 1)[1].strip()
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        history = [item for item in parsed if isinstance(item, dict)]
                except json.JSONDecodeError:
                    history = []
        return history, question

    @staticmethod
    def _is_history_question(normalized: str) -> bool:
        markers = (
            "câu đầu tiên",
            "câu hỏi đầu",
            "tóm tắt hội thoại",
            "đã hỏi",
            "lịch sử hội thoại",
            "những gì tôi đã hỏi",
            "trước đó tôi",
        )
        return any(marker in normalized for marker in markers)

    @staticmethod
    def _is_out_of_scope(normalized: str) -> bool:
        markers = (
            "đặt phòng",
            "thời tiết",
            "nấu",
            "bóng đá",
            "bài thơ",
            "cổ phiếu",
            "netflix",
            "chuyến bay",
            "diện tích hình tròn",
            "tổng thống",
            "booking",
            "weather",
        )
        return any(marker in normalized for marker in markers)

    @staticmethod
    def _has_pronoun_reference(normalized: str) -> bool:
        markers = (
            "người đó",
            "tác giả đó",
            "tác giả này",
            "ông ấy",
            "bà ấy",
            "người này",
            "bài đó",
            "bài báo đó",
            "bài bào đó",
            "that author",
            "the author",
        )
        return any(marker in normalized for marker in markers)

    def _resolve_from_history(self, history: list[dict[str, str]]) -> dict[str, str] | None:
        known = [(name, label) for name, label, _ in self._known_entities()]
        for message in reversed(history):
            content = str(message.get("content", ""))
            lowered = content.casefold()
            for name, label in known:
                if name.casefold() in lowered:
                    return {"text": name, "type": label}
        return None

    @staticmethod
    def _detect_intent(question: str) -> str:
        rules = [
            (
                ("nội dung", "tóm tắt", "về vấn đề gì", "bài đó là gì", "bài báo đó là gì", "paper about"),
                "paper_summary",
            ),
            (("phương pháp phổ biến", "phương pháp nào được dùng nhiều", "top method"), "method_trends"),
            (("bài nào sử dụng phương pháp", "bài báo nào sử dụng", "papers use method"), "method_papers"),
            (("sử dụng phương pháp nào", "dùng phương pháp nào", "methods does"), "paper_methods"),
            (("bài nào được đánh giá trên", "papers evaluated on"), "dataset_papers"),
            (("đánh giá trên bộ dữ liệu nào", "dataset does"), "paper_datasets"),
            (("bài nào giải quyết", "papers address task"), "task_papers"),
            (("giải quyết bài toán nào", "task does"), "paper_tasks"),
            (("đường", "path", "kết nối"), "author_path"),
            (("xếp hạng", "top", "nhiều đồng tác giả"), "network_top"),
            (("tổ chức hợp tác", "institution collaboration"), "org_collaborations"),
            (("trích dẫn", "citation", "cites", "citing"), "paper_citations"),
            (("venue", "hội nghị", "đăng ở"), "paper_venue"),
            (("chủ đề", "topic"), "topic_papers"),
            (("đồng tác giả", "coauthor"), "coauthors"),
            (("tác giả của", "paper authors", "ai viết"), "paper_authors"),
            (("tổ chức của đồng tác giả", "coauthor affiliation"), "coauthor_affiliations"),
            (("tổ chức", "affiliation", "cơ quan"), "author_affiliations"),
            (("bài chung", "shared paper", "cùng viết"), "shared_papers"),
            (("bài báo", "papers", "công bố", "tổng quan", "overview"), "author_papers"),
        ]
        for keywords, intent in rules:
            if any(keyword in question for keyword in keywords):
                return intent
        return "unknown"

    @staticmethod
    def _known_entities() -> list[tuple[str, str, str]]:
        return [
            ("An Nguyen", "Author", "author"),
            ("Binh Tran", "Author", "author"),
            ("Linh Nguyen", "Author", "author"),
            ("Graph Evidence for NLP", "Paper", "paper"),
            ("Safe Language Models", "Paper", "paper"),
            ("Neural Translation Paths", "Paper", "paper"),
            ("Solo Parsing Study", "Paper", "paper"),
            ("Hanoi University of Science and Technology", "Institution", "institution"),
            ("Vietnam National University", "Institution", "institution"),
            ("Retrieval and RAG", "Topic", "topic"),
            ("Safety and LLM evaluation", "Topic", "topic"),
            ("GraphRAG", "Method", "method"),
            ("Qwen", "Method", "method"),
            ("NLPGraph Bench", "Dataset", "dataset"),
            ("SafetyBench", "Dataset", "dataset"),
            ("Question Answering", "Task", "task"),
            ("Safety Evaluation", "Task", "task"),
        ]

    @classmethod
    def _extract_entities(cls, question: str, intent: str) -> list[dict[str, str]]:
        entities: list[dict[str, str]] = []
        lowered = question.casefold()
        for name, label, _ in cls._known_entities():
            if name.casefold() in lowered:
                entities.append({"text": name, "type": label})

        if intent == "network_top":
            return []
        return entities
