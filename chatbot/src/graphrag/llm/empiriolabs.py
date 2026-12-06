"""OpenAI-compatible EmpirioLabs adapter for the raw Qwen3.5-4B model."""

from __future__ import annotations

import httpx

from graphrag.llm.base import LLMResponse


class EmpirioLabsProvider:
    name = "empiriolabs"

    def __init__(self, api_key: str, model: str, timeout_seconds: float) -> None:
        self.model = model
        self.client = httpx.AsyncClient(
            base_url="https://api.empiriolabs.ai/v1",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_seconds,
        )

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> LLMResponse:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "enable_thinking": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            response = await self.client.post("/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty model answer")
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
            raise RuntimeError(f"EmpirioLabs response failed: {type(error).__name__}") from error
        usage = data.get("usage") or {}
        return LLMResponse(
            content=content,
            model=str(data.get("model", self.model)),
            provider=self.name,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

    async def health(self) -> tuple[bool, str]:
        try:
            response = await self.client.get(f"/models/{self.model}")
            response.raise_for_status()
        except httpx.HTTPError as error:
            return False, f"EmpirioLabs unavailable: {type(error).__name__}"
        return True, "EmpirioLabs model ready"

    async def close(self) -> None:
        await self.client.aclose()
