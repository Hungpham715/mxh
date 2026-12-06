"""Public surface of the deterministic fake provider: FakeLLMProvider with
generate(), health(), and close().

The parse/routing heuristics and the per-task responders live in sibling mixin
modules (routing.py, responding.py); FakeLLMProvider inherits them unchanged, so
its behavior is identical to the former single-file fake.py.

Child module of the fake package, split from the former fake.py so that no file
exceeds the project 300-line-per-file limit. All moved code is verbatim.
"""

from __future__ import annotations

import json

from graphrag.llm.base import LLMResponse
from graphrag.llm.fake.responding import _RespondingMixin
from graphrag.llm.fake.routing import _RoutingMixin


class FakeLLMProvider(_RoutingMixin, _RespondingMixin):
    name = "fake"

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> LLMResponse:
        _ = temperature, max_tokens, json_mode
        system = messages[0]["content"] if messages else ""
        user = messages[-1]["content"] if messages else ""

        if "TASK=ROUTE/PARSE" in system:
            content = json.dumps(self._parse(user), ensure_ascii=False)
        elif "TASK=ROUTE_VERIFY" in system:
            content = json.dumps(self._verify_route(user), ensure_ascii=False)
        elif "TASK=REQUESTED_FIELDS" in system:
            content = json.dumps(self._requested_fields(user), ensure_ascii=False)
        elif "TASK=QUERY_KEYWORDS" in system:
            content = json.dumps(self._query_keywords(user), ensure_ascii=False)
        elif "TASK=SUMMARY" in system:
            content = self._summary(user)
        elif "TASK=HISTORY" in system:
            content = self._history_answer(user)
        elif "TASK=ANSWER" in system:
            content = self._answer(user)
        else:
            content = json.dumps({"sufficient": True, "reason_code": "enough"})

        return LLMResponse(content=content, model="deterministic-fixture-v1", provider=self.name)

    async def health(self) -> tuple[bool, str]:
        return True, "deterministic fake provider ready"

    async def close(self) -> None:
        return None
