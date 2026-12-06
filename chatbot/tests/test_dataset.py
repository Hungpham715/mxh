import json
import re
from pathlib import Path

import pytest

from datasets.generate_from_graph import _unique_name_entities, generate
from datasets.schema import QuestionCase, ReviewStatus
from graphrag.models import QueryAction


@pytest.mark.asyncio
async def test_fake_generation_covers_all_query_templates() -> None:
    cases = await generate(provider="fake", seed=42, limit=20, execute=False)
    assert len(cases) == len(QueryAction)
    assert len({case.expected_query.intent for case in cases}) == len(QueryAction)
    assert all(case.review_status == ReviewStatus.NEEDS_REVIEW for case in cases)


def test_sampled_generation_excludes_duplicate_display_names() -> None:
    class Item:
        def __init__(self, item_id: str, name: str) -> None:
            self.id = item_id
            self.name = name

    unique = _unique_name_entities(
        [Item("a1", "Linh Nguyen"), Item("a2", "Linh Nguyen"), Item("a3", "An Nguyen")]
    )
    assert [item.id for item in unique] == ["a3"]


def test_question_case_json_schema_is_serializable() -> None:
    schema = QuestionCase.model_json_schema()
    json.dumps(schema)
    assert schema["title"] == "QuestionCase"


def test_query_txt_is_thirty_sectioned_natural_questions() -> None:
    root = Path(__file__).resolve().parents[1]
    lines = (root / "query.txt").read_text(encoding="utf-8").splitlines()
    headers = [line for line in lines if line.startswith("===")]
    assert len(headers) == 5
    numbered = [line for line in lines if re.match(r"^\d{2}\.\s", line)]
    assert len(numbered) == 30
    questions = [re.sub(r"^\d{2}\.\s+", "", line) for line in numbered]
    assert len(set(questions)) == 30
    assert any("nội dung" in question.casefold() for question in questions)
    assert any("phương pháp" in question.casefold() for question in questions)
    assert any("bộ dữ liệu" in question.casefold() for question in questions)
    assert any("bài toán" in question.casefold() for question in questions)
    assert any("bài báo đó" in question.casefold() for question in questions)
    section_sizes = []
    current = 0
    for line in lines:
        if line.startswith("==="):
            if current:
                section_sizes.append(current)
            current = 0
        elif re.match(r"^\d{2}\.\s", line):
            current += 1
    section_sizes.append(current)
    assert section_sizes == [3, 6, 9, 8, 4]