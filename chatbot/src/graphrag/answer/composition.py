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

from graphrag.answer.base import LIST_CLOSING, LIST_INLINE_LIMIT
from graphrag.models import GraphFact


class CompositionMixin:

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
