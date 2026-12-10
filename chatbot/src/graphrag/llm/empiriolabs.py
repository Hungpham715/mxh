"""OpenAI-compatible EmpirioLabs adapter for the raw Qwen3.5-4B model."""

from __future__ import annotations

import asyncio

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
            data = await self._post_with_retry(payload)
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

    async def _post_with_retry(self, payload: dict[str, object]) -> dict:
        """POST one completion, retrying rate limits (429) and transient 5xx with backoff.

        Honours Retry-After when the server sends it; otherwise backs off 3s, 6s, 12s.
        Every other status keeps the original fail-fast behaviour.
        """
        delay = 3.0
        for attempt in range(4):
            response = await self.client.post("/chat/completions", json=payload)
            if response.status_code != 429 and response.status_code < 500:
                response.raise_for_status()
                return response.json()
            if attempt == 3:
                response.raise_for_status()
            retry_after = response.headers.get("Retry-After", "")
            wait = float(retry_after) if retry_after.isdigit() else delay
            await asyncio.sleep(min(wait, 60.0))
            delay *= 2
        raise RuntimeError("retry loop exhausted")

    async def health(self) -> tuple[bool, str]:
        try:
            response = await self.client.get(f"/models/{self.model}")
            response.raise_for_status()
        except httpx.HTTPError as error:
            return False, f"EmpirioLabs unavailable: {type(error).__name__}"
        return True, "EmpirioLabs model ready"

    async def close(self) -> None:
        await self.client.aclose()
