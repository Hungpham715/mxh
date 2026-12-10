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

from graphrag.answer.base import LIST_INLINE_LIMIT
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

        Short value sets stay in one sentence; longer sets become a readable numbered list.
        """
        grouped = cls._values_by_predicate(facts)
        predicates = set(grouped)
        subject = subject_name or "tác giả bạn hỏi"
        rendered = cls._render_values(values)
        count = len(values)
        amount = f"ít nhất {count}" if truncated or status == "partial" else str(count)

        if "PAPER_ABSTRACT" in predicates:
            abstract = grouped["PAPER_ABSTRACT"][0]
            title = next((fact.title for fact in facts if fact.predicate == "PAPER_ABSTRACT"), None)
            body = f"Tóm tắt bài “{title or 'bài báo bạn hỏi'}”: {abstract}"
            for predicate, label in (
                ("USES_METHOD", "Phương pháp"),
                ("EVALUATED_ON", "Bộ dữ liệu"),
                ("ADDRESSES_TASK", "Bài toán"),
            ):
                if grouped.get(predicate):
                    body += f"\n\n{label}:" + cls._render_values(grouped[predicate])
        elif "COAUTHOR_PATH" in predicates:
            paths = grouped["COAUTHOR_PATH"]
            body = "Chuỗi đồng tác giả ngắn nhất giữa hai người là " + "; ".join(paths)
        elif predicates == {"AUTHORED"}:
            body = f"Trong giai đoạn 2023–2025, {subject} có {amount} bài báo:{rendered}"
        elif "AUTHORED" in predicates and "AFFILIATED_WITH_ON_PAPER" in predicates:
            papers = grouped["AUTHORED"]
            institutions = grouped["AFFILIATED_WITH_ON_PAPER"]
            paper_text = cls._render_values(papers).rstrip()
            institution_text = cls._render_values(institutions).rstrip()
            body = (
                f"**Bài báo của {subject} ({len(papers)}):**{paper_text}"
                f"\n\n**Cơ quan được ghi nhận:**{institution_text}"
            )
            if len(institutions) <= LIST_INLINE_LIMIT:
                body += "."
        elif predicates == {"AFFILIATED_WITH_ON_PAPER"}:
            body = f"Các cơ quan được ghi nhận cùng {subject} trên bài báo:{rendered}"
        elif "COAUTHOR_AFFILIATION_ON_SHARED_PAPER" in predicates:
            body = f"Các cộng sự của {subject} được ghi nhận ở những cơ quan sau:{rendered}"
        elif predicates == {"COAUTHORED_WITH"}:
            body = f"{subject} từng viết bài cùng {amount} tác giả:{rendered}"
        elif predicates == {"SHARED_PAPER_WITH"}:
            body = f"Hai tác giả có {amount} bài viết chung:{rendered}"
        elif predicates <= {"FIRST_AUTHOR_OF", "OTHER_AUTHOR_OF"}:
            body = f"Bài báo có {amount} tác giả:{rendered}"
        elif predicates == {"APPEARS_IN"}:
            body = "Bài báo được công bố tại" + rendered
        elif predicates <= {"CITES_IN_CORPUS", "CITED_BY_IN_CORPUS"}:
            body = f"Có {amount} bài báo liên quan qua trích dẫn:{rendered}"
        elif predicates == {"HAS_LABELLED_PAPER"}:
            body = f"Chủ đề này có {amount} bài báo:{rendered}"
        elif predicates == {"USES_METHOD"}:
            body = f"Bài báo nhắc đến {amount} phương pháp:{rendered}"
        elif predicates == {"EVALUATED_ON"}:
            body = f"Bài báo được đánh giá trên {amount} bộ dữ liệu:{rendered}"
        elif predicates == {"ADDRESSES_TASK"}:
            body = f"Bài báo giải quyết {amount} bài toán:{rendered}"
        elif predicates == {"METHOD_USED_BY_PAPER"}:
            body = f"Có {amount} bài báo sử dụng phương pháp này:{rendered}"
        elif predicates == {"DATASET_USED_BY_PAPER"}:
            body = f"Có {amount} bài báo được đánh giá trên bộ dữ liệu này:{rendered}"
        elif predicates == {"TASK_ADDRESSED_BY_PAPER"}:
            body = f"Có {amount} bài báo giải quyết bài toán này:{rendered}"
        elif predicates <= {"RANKED_BY_COAUTHOR_COUNT", "RANKED_METHOD_BY_PAPER_COUNT"}:
            body = f"Xếp hạng theo dữ liệu hiện có:{rendered}"
        elif predicates == {"ORG_COAUTHORED_WITH"}:
            body = f"Tổ chức này hợp tác với {amount} tổ chức khác:{rendered}"
        else:
            body = f"Tìm thấy {amount} kết quả:{rendered}"

        text = body.strip()
        if not cls._has_long_list(grouped) and not text.endswith((".", "!", "?")):
            text += "."
        return text

    @staticmethod
    def _render_values(values: list[str]) -> str:
        """Natural inline joining for short sets; a Markdown numbered list for long ones.

        The blank lines around the list keep Markdown renderers (the UI uses ReactMarkdown)
        from absorbing surrounding sentences into the list items.
        """
        if len(values) <= LIST_INLINE_LIMIT:
            if len(values) <= 1:
                return " " + "".join(values)
            return " " + ", ".join(values[:-1]) + " và " + values[-1]
        lines = [f"{index}. {value}" for index, value in enumerate(values, start=1)]
        return "\n\n" + "\n".join(lines) + "\n\n"

    @staticmethod
    def _has_long_list(grouped: dict[str, list[str]]) -> bool:
        return any(len(group) > LIST_INLINE_LIMIT for group in grouped.values())
