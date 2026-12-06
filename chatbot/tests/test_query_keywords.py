"""LLM keyword extraction for hybrid search (TASK=QUERY_KEYWORDS, docs/PROMPT_ENGINEERING_PLAN.md)."""

import pytest

from graphrag.factory import build_dependencies
from graphrag.intent_parser import IntentParser
from graphrag.llm.base import LLMResponse
from graphrag.models import ChatRequest
from graphrag.query_keywords import (
    MAX_KEYWORDS,
    QueryKeywordExtractor,
    is_valid_llm_keyword,
    merge_keywords,
    parse_llm_keywords,
)
from graphrag.settings import Settings


class ScriptedLLM:
    """Returns one fixed answer, or raises, and remembers the messages it received."""

    name = "scripted"

    def __init__(self, content: str = "", error: Exception | None = None) -> None:
        self.content = content
        self.error = error
        self.calls: list[list[dict[str, str]]] = []

    async def generate(self, messages, *, temperature, max_tokens, json_mode):
        _ = temperature, max_tokens
        assert json_mode is True
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return LLMResponse(content=self.content, model="scripted", provider=self.name)


# --- Validation -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "keyword",
    ["machine translation", "BERT", "GPT-4", "low-resource languages", "QA"],
)
def test_valid_keywords(keyword):
    assert is_valid_llm_keyword(keyword)


@pytest.mark.parametrize(
    "keyword",
    [
        None,
        42,
        "",
        " ",
        "a",  # too short
        "dịch máy",  # not ASCII: abstracts are English
        "---",  # no letters or digits
        "one two three four five",  # more than 4 words
        "x" * 61,  # too long
        "paper",  # generic
        "Models",  # generic, case-insensitive
        "low_level_keywords",  # schema key written as a value
    ],
)
def test_invalid_keywords(keyword):
    assert not is_valid_llm_keyword(keyword)


def test_parse_puts_low_level_first_and_drops_invalid_values():
    content = (
        '{"high_level_keywords":["machine translation","paper"],'
        '"low_level_keywords":["low-resource languages","ngôn ngữ"]}'
    )
    assert parse_llm_keywords(content) == ["low-resource languages", "machine translation"]


def test_parse_accepts_missing_keys():
    assert parse_llm_keywords('{"low_level_keywords":["BERT"]}') == ["BERT"]


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", '{"high_level_keywords":"machine translation"}'],
)
def test_parse_rejects_wrong_shape(content):
    with pytest.raises(ValueError):
        parse_llm_keywords(content)


def test_merge_keeps_every_rule_keyword_first_and_removes_duplicates():
    merged = merge_keywords(["BERT", "QA"], ["bert", "question answering", "QA", "reading comprehension"])
    assert merged == ["BERT", "QA", "question answering", "reading comprehension"]


def test_merge_never_cuts_rule_keywords_but_caps_llm_additions():
    rule = [f"term{index}" for index in range(MAX_KEYWORDS + 2)]
    assert merge_keywords(rule, ["extra"]) == rule

    merged = merge_keywords(["BERT"], [f"llm{index}" for index in range(20)])
    assert len(merged) == MAX_KEYWORDS
    assert merged[0] == "BERT"


# --- Extractor --------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extractor_adds_llm_keywords_to_rule_keywords():
    llm = ScriptedLLM('{"high_level_keywords":["machine translation"],"low_level_keywords":["NMT"]}')
    result = await QueryKeywordExtractor(llm).extract("Bài nào dùng Transformer cho dịch máy?")
    assert result.keywords == ["Transformer", "NMT", "machine translation"]
    assert result.source == "llm"
    system_prompt = llm.calls[0][0]["content"]
    assert system_prompt.startswith("TASK=QUERY_KEYWORDS")
    assert llm.calls[0][1]["content"] == "QUESTION:\nBài nào dùng Transformer cho dịch máy?"


@pytest.mark.asyncio
async def test_extractor_reports_empty_llm_output():
    llm = ScriptedLLM('{"high_level_keywords":[],"low_level_keywords":[]}')
    result = await QueryKeywordExtractor(llm).extract("Thời tiết thế nào?")
    assert result.keywords == []
    assert result.source == "llm_empty"


@pytest.mark.asyncio
async def test_extractor_keeps_rule_keywords_when_llm_output_is_invalid():
    llm = ScriptedLLM("Sure! The keywords are BERT and QA.")
    result = await QueryKeywordExtractor(llm).extract("Bài nào dùng BERT?")
    assert result.keywords == ["BERT"]
    assert result.source == "rule_only:JSONDecodeError"


@pytest.mark.asyncio
async def test_extractor_keeps_rule_keywords_when_provider_fails():
    llm = ScriptedLLM(error=RuntimeError("Ollama is unavailable"))
    result = await QueryKeywordExtractor(llm).extract("Bài nào dùng BERT?")
    assert result.keywords == ["BERT"]
    assert result.source == "rule_only:RuntimeError"


# --- Wiring -----------------------------------------------------------------------------------


def test_llm_keywords_are_off_by_default():
    _, _, workflow = build_dependencies(Settings())
    assert workflow.hybrid is not None
    assert workflow.hybrid.keyword_extractor is None


def test_setting_turns_llm_keywords_on():
    _, _, workflow = build_dependencies(Settings(hybrid_llm_keywords=True))
    assert isinstance(workflow.hybrid.keyword_extractor, QueryKeywordExtractor)


def _topic_parse(topic: str) -> str:
    return (
        '{"route":"graph_qa","intent":"topic_papers",'
        f'"entities":[{{"text":"{topic}","type":"Topic"}}],'
        '"missing_fields":[],"filters":{"year_from":null,"year_to":null,"topic_id":null,'
        '"citation_direction":"both"},"requested_fields":[],"history_refs":[],'
        '"unsupported":false,"parse_source":"llm"}'
    )


class SequenceLLM:
    name = "scripted"

    def __init__(self, payloads: list[str], default: str) -> None:
        self.payloads = list(payloads)
        self.default = default

    async def generate(self, messages, *, temperature, max_tokens, json_mode):
        _ = messages, temperature, max_tokens, json_mode
        content = self.payloads.pop(0) if self.payloads else self.default
        return LLMResponse(content=content, model="scripted", provider=self.name)


@pytest.mark.asyncio
async def test_workflow_trace_shows_llm_keywords_for_a_vietnamese_question():
    settings = Settings(hybrid_min_similarity=0.3, hybrid_llm_keywords=True)
    _, _, workflow = build_dependencies(settings)
    topic = "dịch máy"
    workflow.parser = IntentParser(SequenceLLM([_topic_parse(topic), '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=f"Bài báo nào về {topic}?", debug=True))
    hybrid_steps = [step for step in response.trace if step.action == "hybrid_search"]
    assert hybrid_steps, response.trace
    detail = hybrid_steps[-1].detail
    # The fake provider's glossary turns "dịch máy" into English keywords.
    assert "keywords=translation,machine translation" in detail
    assert "keyword_source=llm" in detail


@pytest.mark.asyncio
async def test_keyword_llm_call_is_counted():
    question = "Bài báo nào về dịch máy?"
    counts = {}
    for enabled in (False, True):
        _, _, workflow = build_dependencies(Settings(hybrid_min_similarity=0.3, hybrid_llm_keywords=enabled))
        parse = _topic_parse("dịch máy")
        workflow.parser = IntentParser(SequenceLLM([parse, '{"route":"graph_qa"}'], default="{}"))
        response = await workflow.run(ChatRequest(question=question, debug=True))
        counts[enabled] = response.llm_calls
    assert counts[True] == counts[False] + 1


@pytest.mark.asyncio
async def test_workflow_trace_is_unchanged_when_llm_keywords_are_off():
    _, _, workflow = build_dependencies(Settings(hybrid_min_similarity=0.3))
    topic = "dịch máy"
    workflow.parser = IntentParser(SequenceLLM([_topic_parse(topic), '{"route":"graph_qa"}'], default="{}"))
    response = await workflow.run(ChatRequest(question=f"Bài báo nào về {topic}?", debug=True))
    hybrid_steps = [step for step in response.trace if step.action == "hybrid_search"]
    assert hybrid_steps, response.trace
    assert "keywords=-" in hybrid_steps[-1].detail
    assert "keyword_source" not in hybrid_steps[-1].detail
