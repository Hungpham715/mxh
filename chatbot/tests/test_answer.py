import re

import pytest

from graphrag.answer import GroundedAnswerGenerator
from graphrag.llm.base import LLMResponse
from graphrag.models import GraphFact


class EchoProvider:
    async def generate(self, messages, *, temperature, max_tokens, json_mode):
        _ = temperature, max_tokens, json_mode
        return LLMResponse(
            content=messages[-1]["content"].split("QUESTION:\n", 1)[-1],
            model="echo",
            provider="test",
        )


@pytest.mark.asyncio
async def test_history_echo_is_replaced_by_first_validated_user_turn() -> None:
    generator = GroundedAnswerGenerator(EchoProvider())
    answer = await generator.generate_from_history(
        "Câu hỏi đầu tiên tôi hỏi bạn là gì?",
        [
            {"role": "user", "content": "Các bài báo của Antoine Simoulin?"},
            {"role": "assistant", "content": "Đã tìm thấy."},
        ],
    )
    assert answer == "Các bài báo của Antoine Simoulin?"


class ScriptedProvider:
    """Returns a fixed answer text; records whether it was called."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    async def generate(self, messages, *, temperature, max_tokens, json_mode):
        _ = messages, temperature, max_tokens, json_mode
        self.calls += 1
        return LLMResponse(content=self.text, model="scripted", provider="test")


class ExplodingProvider:
    async def generate(self, messages, *, temperature, max_tokens, json_mode):
        raise AssertionError("LLM must not be called for long lists")


def _authored_fact(fact_id: str, title: str) -> GraphFact:
    return GraphFact(
        fact_id=fact_id,
        subject_id="author:an",
        predicate="AUTHORED",
        object_id=f"paper:{fact_id}",
        value={"name": title},
        claim_type="graph_relation",
    )


@pytest.mark.asyncio
async def test_natural_answer_embeds_every_value_and_subject() -> None:
    facts = [_authored_fact("p1", "Paper One"), _authored_fact("p2", "Paper Two")]
    provider = ScriptedProvider("An Nguyen có 2 bài: Paper One và Paper Two.")
    generator = GroundedAnswerGenerator(provider)
    answer = await generator.generate(
        "An Nguyen có những bài báo nào?", facts, "answered", subject_name="An Nguyen"
    )
    assert answer.values == ["Paper One", "Paper Two"]
    assert "Paper One" in answer.text and "Paper Two" in answer.text
    assert answer.text.startswith("An Nguyen")


@pytest.mark.asyncio
async def test_llm_answer_missing_a_value_falls_back_to_complete_template() -> None:
    facts = [_authored_fact("p1", "Paper One"), _authored_fact("p2", "Paper Two")]
    provider = ScriptedProvider("Dạ, An Nguyen có bài Paper One.")  # omits Paper Two
    generator = GroundedAnswerGenerator(provider)
    answer = await generator.generate(
        "An Nguyen có những bài báo nào?", facts, "answered", subject_name="An Nguyen"
    )
    assert provider.calls == 1
    assert "Paper One" in answer.text and "Paper Two" in answer.text
    assert answer.values == ["Paper One", "Paper Two"]


@pytest.mark.asyncio
async def test_long_list_skips_llm_and_stays_complete() -> None:
    facts = [_authored_fact(f"p{i}", f"Paper Title Number {i}") for i in range(9)]
    generator = GroundedAnswerGenerator(ExplodingProvider())
    answer = await generator.generate(
        "An Nguyen có những bài báo nào?", facts, "answered", subject_name="An Nguyen"
    )
    assert len(answer.values) == 9
    for fact in facts:
        assert fact.value["name"] in answer.text


@pytest.mark.asyncio
async def test_count_answer_has_exactly_one_number() -> None:
    facts = [_authored_fact("p1", "Paper One"), _authored_fact("p2", "Paper Two")]
    generator = GroundedAnswerGenerator(ExplodingProvider())
    answer = await generator.generate(
        "An Nguyen có bao nhiêu bài báo?", facts, "answered", requested_fields=["count"]
    )
    assert answer.values == ["2"]
    assert re.findall(r"\d+", answer.text) == ["2"]


@pytest.mark.asyncio
async def test_profile_answer_separates_papers_from_institutions() -> None:
    facts = [
        _authored_fact("p1", "Paper One"),
        GraphFact(
            fact_id="a1",
            subject_id="author:an",
            predicate="AFFILIATED_WITH_ON_PAPER",
            object_id="inst:hust",
            value={"name": "HUST"},
            claim_type="graph_relation",
        ),
    ]
    provider = ScriptedProvider("Dạ, không có gì.")  # missing values -> deterministic fallback
    generator = GroundedAnswerGenerator(provider)
    answer = await generator.generate(
        "Hồ sơ công bố của An Nguyen?", facts, "answered", subject_name="An Nguyen"
    )
    assert answer.values == ["Paper One", "HUST"]
    profile_text = answer.text.casefold()
    assert "bài báo" in profile_text and "cơ quan" in profile_text


@pytest.mark.asyncio
async def test_truncated_answer_states_limit_naturally() -> None:
    facts = [_authored_fact("p1", "Paper One")]
    provider = ScriptedProvider("Dạ, không có gì.")  # missing values -> deterministic fallback
    generator = GroundedAnswerGenerator(provider)
    answer = await generator.generate(
        "An Nguyen có những bài báo nào?", facts, "partial", truncated=True, subject_name="An Nguyen"
    )
    assert "ít nhất 1 bài báo" in answer.text
    assert "Paper One" in answer.text


def test_path_orientation_is_canonicalized_both_ways() -> None:
    from graphrag.answer import compose_grounded_answer

    def path_fact(names: list[str]) -> GraphFact:
        return GraphFact(
            fact_id="path-1",
            subject_id="author:left",
            predicate="COAUTHOR_PATH",
            object_id="author:right",
            value={"author_names": names, "hop_count": len(names) - 1},
            claim_type="graph_relation",
        )

    forward = compose_grounded_answer([path_fact(["Yihong Wu", "Kelong Mao", "Zhisong Zhang"])])
    backward = compose_grounded_answer([path_fact(["Zhisong Zhang", "Kelong Mao", "Yihong Wu"])])
    assert forward.values == backward.values
    assert "Kelong Mao" in forward.values[0]
    # A different bridge is still a different answer.
    other_bridge = compose_grounded_answer([path_fact(["Yihong Wu", "Someone Else", "Zhisong Zhang"])])
    assert other_bridge.values != forward.values


def test_long_list_renders_numbered_lines_without_boilerplate_closing() -> None:
    from graphrag.answer import compose_grounded_answer

    facts = [_authored_fact(f"p{i}", f"Paper Title Number {i}") for i in range(12)]
    answer = compose_grounded_answer(facts, subject_name="An Nguyen")
    assert len(answer.values) == 12
    assert "1. Paper Title Number 0" in answer.text
    assert "12. Paper Title Number 11" in answer.text
    assert answer.text.startswith("Trong giai đoạn 2023–2025")
    assert "cứ hỏi em nhé" not in answer.text
    for fact in facts:
        assert fact.value["name"] in answer.text


def test_short_list_stays_one_natural_sentence() -> None:
    from graphrag.answer import compose_grounded_answer

    facts = [_authored_fact("p1", "Paper One"), _authored_fact("p2", "Paper Two")]
    answer = compose_grounded_answer(facts, subject_name="An Nguyen")
    assert "\n" not in answer.text
    assert "Paper One và Paper Two" in answer.text
    assert answer.text.endswith(".")


def test_profile_long_papers_short_institutions_stays_readable() -> None:
    from graphrag.answer import compose_grounded_answer

    facts = [_authored_fact(f"p{i}", f"Paper Title Number {i}") for i in range(10)]
    facts.append(
        GraphFact(
            fact_id="a1",
            subject_id="author:an",
            predicate="AFFILIATED_WITH_ON_PAPER",
            object_id="inst:hust",
            value={"name": "HUST"},
            claim_type="graph_relation",
        )
    )
    answer = compose_grounded_answer(facts, subject_name="An Nguyen")
    assert "10. Paper Title Number 9" in answer.text
    assert "HUST." in answer.text
    assert "cứ hỏi em nhé" not in answer.text
    assert "HUST.Mình" not in answer.text
