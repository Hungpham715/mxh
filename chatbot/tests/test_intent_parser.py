import pytest

from graphrag.intent_parser import IntentParser
from graphrag.llm.base import LLMResponse
from graphrag.models import EntityMention, IntentName, QueryIntent


class MalformedProvider:
    name = "malformed"

    async def generate(self, messages, *, temperature, max_tokens, json_mode):
        _ = messages, temperature, max_tokens, json_mode
        return LLMResponse(content="not-json", model="broken", provider=self.name)

    async def health(self):
        return True, "test"

    async def close(self):
        return None


@pytest.mark.asyncio
async def test_malformed_json_retries_once_then_uses_certain_rule() -> None:
    parser = IntentParser(MalformedProvider())
    intent, calls = await parser.parse('Bài báo của "An Nguyen"')
    assert calls == 2
    assert intent.intent == IntentName.AUTHOR_PAPERS
    assert intent.parse_source == "rules_fallback"


@pytest.mark.asyncio
async def test_malformed_json_without_certain_rule_errors() -> None:
    parser = IntentParser(MalformedProvider())
    with pytest.raises(ValueError, match="after one retry"):
        await parser.parse("xin chào")


class ScriptedProvider:
    """Returns a fixed model output so we can test the deterministic reconcile layer."""

    name = "scripted"

    def __init__(self, payload: str) -> None:
        self.payload = payload

    async def generate(self, messages, *, temperature, max_tokens, json_mode):
        _ = messages, temperature, max_tokens, json_mode
        return LLMResponse(content=self.payload, model="scripted", provider=self.name)

    async def health(self):
        return True, "test"

    async def close(self):
        return None


class SequenceProvider(ScriptedProvider):
    """Returns a sequence of outputs so a correction retry can be verified."""

    def __init__(self, payloads: list[str]) -> None:
        self.payloads = list(payloads)

    async def generate(self, messages, *, temperature, max_tokens, json_mode):
        _ = messages, temperature, max_tokens, json_mode
        return LLMResponse(content=self.payloads.pop(0), model="scripted", provider=self.name)


_CONTRACT = (
    '"filters":{"year_from":null,"year_to":null,"topic_id":null,"citation_direction":"both"},'
    '"requested_fields":[],"history_refs":[],"unsupported":false,"parse_source":"llm"'
)


@pytest.mark.asyncio
async def test_entity_type_mismatch_gets_one_model_correction_retry() -> None:
    wrong = (
        '{"route":"graph_qa","intent":"org_collaborations",'
        '"entities":[{"text":"Maosong Sun","type":"Author"}],'
        f'"missing_fields":[],{_CONTRACT}}}'
    )
    corrected = (
        '{"route":"graph_qa","intent":"author_affiliations",'
        '"entities":[{"text":"Maosong Sun","type":"Author"}],'
        f'"missing_fields":[],{_CONTRACT}}}'
    )
    parser = IntentParser(SequenceProvider([wrong, corrected]))
    intent, calls = await parser.parse("Cơ quan của Maosong Sun theo từng bài báo?")
    assert calls == 2
    assert intent.intent == IntentName.AUTHOR_AFFILIATIONS


@pytest.mark.asyncio
async def test_contradictory_clarify_with_entity_is_promoted_to_graph_qa() -> None:
    payload = (
        '{"route":"clarify","intent":"coauthors","entities":[{"text":"Junjie Ye","type":"Author"}],'
        f'"missing_fields":[],{_CONTRACT}}}'
    )
    parser = IntentParser(ScriptedProvider(payload))
    intent, _ = await parser.parse("Đồng tác giả của Junjie Ye là ai?")
    assert intent.route.value == "graph_qa"
    assert intent.intent == IntentName.COAUTHORS


@pytest.mark.asyncio
async def test_genuine_clarify_without_entity_is_preserved() -> None:
    payload = (
        '{"route":"clarify","intent":"author_papers","entities":[],'
        f'"missing_fields":["author_reference"],{_CONTRACT}}}'
    )
    parser = IntentParser(ScriptedProvider(payload))
    intent, _ = await parser.parse("Các bài báo của tác giả đó?")
    assert intent.route.value == "clarify"


@pytest.mark.asyncio
async def test_unknown_intent_ranking_rescued_by_rules_fallback() -> None:
    payload = (
        '{"route":"clarify","intent":"unknown","entities":[],'
        f'"missing_fields":["author_reference"],{_CONTRACT}}}'
    )
    parser = IntentParser(ScriptedProvider(payload))
    intent, _ = await parser.parse("Top tác giả theo số đồng tác giả riêng biệt là ai?")
    assert intent.intent == IntentName.NETWORK_TOP
    assert intent.parse_source == "rules_fallback"


@pytest.mark.asyncio
async def test_history_meta_question_rescued_by_rules_fallback() -> None:
    payload = f'{{"route":"graph_qa","intent":"unknown","entities":[],"missing_fields":[],{_CONTRACT}}}'
    parser = IntentParser(ScriptedProvider(payload))
    intent, _ = await parser.parse("Câu hỏi đầu tiên tôi hỏi bạn là gì?")
    assert intent.route.value == "chat_history"
    assert intent.parse_source == "rules_fallback"


@pytest.mark.asyncio
async def test_assistant_self_introduction_is_not_misrouted_as_chat_history() -> None:
    payload = f'{{"route":"chat_history","intent":"unknown","entities":[],{_CONTRACT}}}'
    parser = IntentParser(ScriptedProvider(payload))
    intent, _ = await parser.parse("Trước khi bắt đầu, bạn giới thiệu ngắn gọn về mình được chứ?")
    assert intent.route.value == "out_of_scope"
    assert intent.unsupported is True
    assert intent.parse_source == "rules_fallback"


@pytest.mark.asyncio
async def test_network_top_discards_model_added_generic_entity() -> None:
    payload = (
        '{"route":"graph_qa","intent":"network_top",'
        '"entities":[{"text":"tác giả","type":"Author"}],'
        f'"missing_fields":[],{_CONTRACT}}}'
    )
    parser = IntentParser(ScriptedProvider(payload))
    intent, _ = await parser.parse("Top tác giả theo số đồng tác giả riêng biệt là ai?")
    assert intent.intent == IntentName.NETWORK_TOP
    assert intent.entities == []


@pytest.mark.asyncio
async def test_entity_free_graph_intent_overrides_contradictory_out_of_scope_route() -> None:
    payload = (
        '{"route":"out_of_scope","intent":"method_trends","entities":[],'
        '"filters":{"year_from":2025,"year_to":2025,"topic_id":null,'
        '"citation_direction":"both"},"requested_fields":[],"missing_fields":[],'
        '"history_refs":[],"unsupported":true,"parse_source":"llm"}'
    )
    parser = IntentParser(ScriptedProvider(payload))
    intent, calls = await parser.parse("Phương pháp nào được dùng nhiều nhất năm 2025?")
    assert calls == 1
    assert intent.route.value == "graph_qa"
    assert intent.intent == IntentName.METHOD_TRENDS
    assert intent.unsupported is False


@pytest.mark.asyncio
async def test_route_verifier_uses_llm_semantics_without_catalog_keywords() -> None:
    parser = IntentParser(ScriptedProvider('{"route":"out_of_scope"}'))
    previous = QueryIntent(
        route="graph_qa",
        intent=IntentName.AUTHOR_PAPERS,
        entities=[EntityMention(text="1", type="Unknown")],
    )
    route, calls = await parser.verify_route_without_catalog("1 cộng 1 bằng mấy?", [], previous)
    assert calls == 1
    assert route is not None and route.value == "out_of_scope"


@pytest.mark.asyncio
async def test_catalog_context_repair_keeps_llm_semantics_but_enforces_trusted_entity_type() -> None:
    wrong = (
        '{"route":"graph_qa","intent":"org_collaborations",'
        '"entities":[{"text":"An Nguyen","type":"Institution"}],'
        f'"missing_fields":[],{_CONTRACT}}}'
    )
    corrected = '{"intent":"author_affiliations"}'
    parser = IntentParser(SequenceProvider([wrong, corrected]))
    intent, _ = await parser.parse("Tổ chức của An Nguyen theo từng bài báo?")
    repaired, calls = await parser.repair_with_catalog_context(
        "Tổ chức của An Nguyen theo từng bài báo?",
        [],
        intent,
        [EntityMention(text="An Nguyen", type="Author")],
    )
    assert calls == 1
    assert repaired is not None
    assert repaired.intent == IntentName.AUTHOR_AFFILIATIONS
    assert repaired.entities == [EntityMention(text="An Nguyen", type="Author")]


@pytest.mark.asyncio
async def test_catalog_context_repair_can_preserve_out_of_scope_decision() -> None:
    prior = f'{{"route":"out_of_scope","intent":"unknown","entities":[],"missing_fields":[],{_CONTRACT}}}'
    parser = IntentParser(SequenceProvider([prior, '{"intent":"unknown"}']))
    intent, _ = await parser.parse("Thời tiết ở nơi An Nguyen làm việc?")
    repaired, calls = await parser.repair_with_catalog_context(
        "Thời tiết ở nơi An Nguyen làm việc?",
        [],
        intent,
        [EntityMention(text="An Nguyen", type="Author")],
    )
    assert calls == 1
    assert repaired is None


@pytest.mark.asyncio
async def test_catalog_verifier_cannot_drop_satisfied_two_entity_contract() -> None:
    parser = IntentParser(ScriptedProvider('{"intent":"coauthors"}'))
    prior = QueryIntent(
        intent=IntentName.AUTHOR_PATH,
        entities=[
            EntityMention(text="Alice", type="Author"),
            EntityMention(text="Bob", type="Author"),
        ],
    )
    repaired, calls = await parser.repair_with_catalog_context(
        "Đường đồng tác giả giữa Alice và Bob là gì?",
        [],
        prior,
        [
            EntityMention(text="Alice", type="Author"),
            EntityMention(text="Bob", type="Author"),
        ],
    )
    assert calls == 1
    assert repaired == prior


@pytest.mark.parametrize(
    ("question", "mentions", "expected"),
    [
        (
            "Alice và Bob có mối liên hệ gián tiếp nào qua mạng đồng tác giả không?",
            [EntityMention(text="Alice", type="Author"), EntityMention(text="Bob", type="Author")],
            IntentName.AUTHOR_PATH,
        ),
        (
            "Alice và Bob được nối với nhau qua cộng sự nào trong corpus?",
            [EntityMention(text="Alice", type="Author"), EntityMention(text="Bob", type="Author")],
            IntentName.AUTHOR_PATH,
        ),
        (
            "Trong corpus, Alice từng viết bài cùng những ai?",
            [EntityMention(text="Alice", type="Author")],
            IntentName.COAUTHORS,
        ),
        (
            "Các cộng sự của Alice thuộc tổ chức nào?",
            [EntityMention(text="Alice", type="Author")],
            IntentName.COAUTHOR_AFFILIATIONS,
        ),
        (
            "Cho mình các bài của Alice, kèm cơ quan trên từng bài.",
            [EntityMention(text="Alice", type="Author")],
            IntentName.AUTHOR_PAPERS,
        ),
        (
            "Bài Paper X do những ai viết?",
            [EntityMention(text="Paper X", type="Paper")],
            IntentName.PAPER_AUTHORS,
        ),
        (
            "Cho mình biết các cộng sự đã viết bài cùng Alice.",
            [EntityMention(text="Alice", type="Author")],
            IntentName.COAUTHORS,
        ),
        (
            "Alice đã cộng tác với những ai?",
            [EntityMention(text="Alice", type="Author")],
            IntentName.COAUTHORS,
        ),
        (
            "Alice có bao nhiêu đồng tác giả?",
            [EntityMention(text="Alice", type="Author")],
            IntentName.COAUTHORS,
        ),
        (
            "Ai từng cùng đứng tên bài báo với Alice?",
            [EntityMention(text="Alice", type="Author")],
            IntentName.COAUTHORS,
        ),
        (
            "Alice làm việc ở cơ quan nào theo các bài báo?",
            [EntityMention(text="Alice", type="Author")],
            IntentName.AUTHOR_AFFILIATIONS,
        ),
        (
            "Cơ quan của Alice được ghi nhận là gì?",
            [EntityMention(text="Alice", type="Author")],
            IntentName.AUTHOR_AFFILIATIONS,
        ),
        (
            "Alice thuộc tổ chức nào trong các bài đã viết?",
            [EntityMention(text="Alice", type="Author")],
            IntentName.AUTHOR_AFFILIATIONS,
        ),
        (
            "Những người viết chung bài với Alice thuộc viện/trường nào?",
            [EntityMention(text="Alice", type="Author")],
            IntentName.COAUTHOR_AFFILIATIONS,
        ),
        (
            "Tổng hợp giúp mình công bố của Alice kèm cơ quan trên từng bài.",
            [EntityMention(text="Alice", type="Author")],
            IntentName.AUTHOR_PAPERS,
        ),
        (
            "Bài Paper X được viết bởi những ai?",
            [EntityMention(text="Paper X", type="Paper")],
            IntentName.PAPER_AUTHORS,
        ),
        (
            "Những ai đứng tên bài Paper X?",
            [EntityMention(text="Paper X", type="Paper")],
            IntentName.PAPER_AUTHORS,
        ),
        (
            "Alice và Bob có bài báo chung nào?",
            [EntityMention(text="Alice", type="Author"), EntityMention(text="Bob", type="Author")],
            IntentName.SHARED_PAPERS,
        ),
        (
            "Những bài nào được viết bởi cả Alice và Bob?",
            [EntityMention(text="Alice", type="Author"), EntityMention(text="Bob", type="Author")],
            IntentName.SHARED_PAPERS,
        ),
        (
            "Alice với Bob từng cùng đứng tên bài nào?",
            [EntityMention(text="Alice", type="Author"), EntityMention(text="Bob", type="Author")],
            IntentName.SHARED_PAPERS,
        ),
        (
            "Những bài nào được gắn chủ đề Summarization?",
            [EntityMention(text="Summarization", type="Topic")],
            IntentName.TOPIC_PAPERS,
        ),
        (
            "Những bài nào sử dụng phương pháp BERT?",
            [EntityMention(text="BERT", type="Method")],
            IntentName.METHOD_PAPERS,
        ),
        (
            "Những bài nào được đánh giá trên SQuAD?",
            [EntityMention(text="SQuAD", type="Dataset")],
            IntentName.DATASET_PAPERS,
        ),
        (
            "Những bài nào giải quyết bài toán Machine Translation?",
            [EntityMention(text="Machine Translation", type="Task")],
            IntentName.TASK_PAPERS,
        ),
    ],
)
def test_catalog_relation_cues_reconcile_humanlike_questions(
    question: str, mentions: list[EntityMention], expected: IntentName
) -> None:
    prior = QueryIntent(route="graph_qa", intent=IntentName.UNKNOWN, entities=[])
    reconciled = IntentParser.reconcile_catalog_relation_cues(question, prior, mentions)
    assert reconciled.intent == expected
    assert reconciled.entities == mentions
    if expected == IntentName.AUTHOR_PAPERS:
        assert reconciled.requested_fields == ["affiliations"]


def test_type_word_decides_when_a_name_exists_as_multiple_entity_types() -> None:
    topic = EntityMention(text="Summarization", type="Topic")
    dataset = EntityMention(text="Summarization", type="Dataset")
    prior = QueryIntent(route="graph_qa", intent=IntentName.DATASET_PAPERS, entities=[dataset])
    reconciled = IntentParser.reconcile_catalog_relation_cues(
        "Những bài nào được gắn chủ đề Summarization?", prior, [topic, dataset]
    )
    assert reconciled.intent == IntentName.TOPIC_PAPERS
    assert reconciled.entities == [topic]


@pytest.mark.asyncio
async def test_answer_mode_classifier_defaults_to_values_and_accepts_explicit_quantity() -> None:
    # Explicit quantity interrogatives are decided in code (same list as ANSWER_MODE_SYSTEM):
    # no LLM call, and a weak-model "values" answer can never downgrade them.
    quantity = IntentParser(ScriptedProvider('{"fields":[]}'))
    fields, calls = await quantity.classify_requested_fields("Alice có bao nhiêu bài báo?", "author_papers")
    assert calls == 1
    assert fields == ["count"]

    values = IntentParser(ScriptedProvider('{"values":["Alice"]}'))
    fields, calls = await values.classify_requested_fields("Đồng tác giả của Alice là ai?", "coauthors")
    assert calls == 0
    assert fields == []

    profile = IntentParser(ScriptedProvider('{"fields":["affiliations"]}'))
    fields, calls = await profile.classify_requested_fields("Tổng quan về Alice", "author_papers")
    assert calls == 1 and fields == ["affiliations"]


@pytest.mark.asyncio
async def test_out_of_vocabulary_entity_type_is_coerced_to_unknown() -> None:
    payload = (
        '{"route":"clarify","intent":"unknown","entities":[{"text":"1","type":"number"}],'
        f'"missing_fields":["amount"],{_CONTRACT}}}'
    )
    parser = IntentParser(ScriptedProvider(payload))
    intent, _ = await parser.parse("1 cộng 1 bằng mấy?")
    assert intent.entities[0].type == "Unknown"


@pytest.mark.asyncio
async def test_textless_entity_entry_does_not_fail_the_whole_parse() -> None:
    # Real observed Qwen output for a year-filter question: a stray filter object inside
    # entities. The valid mention, intent, and filters must survive.
    payload = (
        '{"route":"graph_qa","intent":"author_papers",'
        '"entities":[{"text":"Xipeng Qiu","type":"Author"},{"year_from":2024,"year_to":2025}],'
        '"filters":{"year_from":2024,"year_to":2025,"topic_id":null,"citation_direction":"both"},'
        '"requested_fields":[],"missing_fields":[],"history_refs":[],'
        '"unsupported":false,"parse_source":"llm"}'
    )
    parser = IntentParser(ScriptedProvider(payload))
    intent, calls = await parser.parse("Bài báo của Xipeng Qiu từ năm 2024 đến 2025?")
    assert calls == 1
    assert intent.intent == IntentName.AUTHOR_PAPERS
    assert [mention.text for mention in intent.entities] == ["Xipeng Qiu"]
    assert (intent.filters.year_from, intent.filters.year_to) == (2024, 2025)


@pytest.mark.asyncio
async def test_ungrounded_entity_mentions_get_one_retry_then_are_dropped() -> None:
    payload = (
        '{"route":"graph_qa","intent":"author_papers","entities":[{"text":"that author","type":"Author"}],'
        f'"missing_fields":[],{_CONTRACT}}}'
    )
    parser = IntentParser(ScriptedProvider(payload))
    intent, calls = await parser.parse("Các bài báo của tác giả đó?")
    assert calls == 2
    assert intent.entities == []


@pytest.mark.asyncio
async def test_grounded_mentions_survive_diacritic_and_case_differences() -> None:
    payload = (
        '{"route":"graph_qa","intent":"author_papers","entities":[{"text":"MAOSONG SUN","type":"Author"}],'
        f'"missing_fields":[],{_CONTRACT}}}'
    )
    parser = IntentParser(ScriptedProvider(payload))
    intent, calls = await parser.parse("Cơ quan của Maosong Sun theo từng bài báo?")
    assert calls == 1
    assert [mention.text for mention in intent.entities] == ["MAOSONG SUN"]


@pytest.mark.asyncio
async def test_clarify_without_missing_fields_gets_one_contract_retry() -> None:
    contradictory = f'{{"route":"clarify","intent":"unknown","entities":[],"missing_fields":[],{_CONTRACT}}}'
    corrected = f'{{"route":"out_of_scope","intent":"unknown","entities":[],"missing_fields":[],{_CONTRACT}}}'
    parser = IntentParser(SequenceProvider([contradictory, corrected]))
    intent, calls = await parser.parse("Công thức tính diện tích hình tròn?")
    assert calls == 2
    assert intent.route.value == "out_of_scope"


@pytest.mark.asyncio
async def test_relationship_tie_break_can_keep_first_or_accept_candidate() -> None:
    keep = IntentParser(ScriptedProvider('{"choice":"A"}'))
    chosen, calls = await keep.choose_between_intents(
        "Các công trình của Alice?", IntentName.AUTHOR_PAPERS, IntentName.AUTHOR_AFFILIATIONS
    )
    assert calls == 1
    assert chosen == IntentName.AUTHOR_PAPERS

    accept = IntentParser(ScriptedProvider('{"choice":"B"}'))
    chosen, _ = await accept.choose_between_intents(
        "Đồng tác giả của Alice?", IntentName.AUTHOR_PAPERS, IntentName.COAUTHORS
    )
    assert chosen == IntentName.COAUTHORS


@pytest.mark.asyncio
async def test_catalog_repair_retries_choice_that_violates_entity_arity() -> None:
    parser = IntentParser(SequenceProvider(['{"intent":"shared_papers"}', '{"intent":"coauthors"}']))
    prior = QueryIntent(
        intent=IntentName.SHARED_PAPERS,
        entities=[
            EntityMention(text="Alice", type="Author"),
            EntityMention(text="unknown", type="Unknown"),
        ],
    )
    repaired, calls = await parser.repair_with_catalog_context(
        "Alice đã viết bài cùng những ai?",
        [],
        prior,
        [EntityMention(text="Alice", type="Author")],
    )
    assert calls == 2
    assert repaired is not None
    assert repaired.intent == IntentName.COAUTHORS
