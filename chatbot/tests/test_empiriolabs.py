"""Provider contract and explicit local/API profile selection."""

import json
from pathlib import Path

import httpx
import pytest

from graphrag.llm.empiriolabs import EmpirioLabsProvider
from graphrag.settings import Settings


@pytest.mark.asyncio
async def test_empiriolabs_json_completion_uses_raw_model() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["model"] == "qwen3-5-4b"
        assert body["enable_thinking"] is False
        assert body["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            json={
                "model": "qwen3-5-4b",
                "choices": [{"message": {"content": '{"ok":true}'}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4},
            },
        )

    provider = EmpirioLabsProvider("test-key", "qwen3-5-4b", 10)
    await provider.client.aclose()
    provider.client = httpx.AsyncClient(
        base_url="https://api.empiriolabs.ai/v1",
        headers={"Authorization": "Bearer test-key"},
        transport=httpx.MockTransport(respond),
    )
    try:
        result = await provider.generate(
            [{"role": "user", "content": "test"}], temperature=0, max_tokens=50, json_mode=True
        )
        assert (result.content, result.provider, result.prompt_tokens) == (
            '{"ok":true}', "empiriolabs", 8
        )
    finally:
        await provider.close()


@pytest.mark.parametrize("local,expected", [("true", "ollama"), ("false", "empiriolabs")])
def test_local_switch_selects_explicit_provider(
    monkeypatch: pytest.MonkeyPatch, local: str, expected: str
) -> None:
    values = {
        "APP_MODE": "real",
        "GRAPH_PROVIDER": "neo4j",
        "LLM_PROVIDER": "fake",
        "LOCAL": local,
        "NEO4J_URI": "neo4j+s://example.invalid",
        "NEO4J_USERNAME": "neo4j",
        "NEO4J_PASSWORD": "test-password",
        "EMPIRIOLABS_API_KEY": "test-key",
        "MAX_GRAPH_HOPS": "5",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    settings = Settings.from_env(Path("/nonexistent/.env"))
    assert settings.llm_provider == expected
    assert settings.max_graph_hops == 5
