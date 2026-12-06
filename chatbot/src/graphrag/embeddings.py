"""Query embedding providers for hybrid (vector + keyword) retrieval.

The real provider must use the same model that embedded the abstract chunks offline
(`offline/data/vectors/manifest.json`). The fake provider is deterministic and only for fake mode.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx


class EmbeddingProvider(Protocol):
    name: str

    async def embed(self, text: str) -> list[float]: ...

    async def close(self) -> None: ...


class OllamaEmbedder:
    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout_seconds: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.client = httpx.AsyncClient(timeout=timeout_seconds)

    async def embed(self, text: str) -> list[float]:
        try:
            response = await self.client.post(
                f"{self.base_url}/api/embed", json={"model": self.model, "input": [text]}
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise RuntimeError(
                f"Ollama embedding failed; run `ollama pull {self.model}`"
            ) from error
        vectors = response.json().get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != 1 or not vectors[0]:
            raise RuntimeError("Ollama returned no embedding")
        return [float(value) for value in vectors[0]]

    async def close(self) -> None:
        await self.client.aclose()


class FakeEmbedder:
    """Hashed bag-of-words vector: same words -> high cosine. Deterministic, no network."""

    name = "fake"
    dimensions = 256

    async def embed(self, text: str) -> list[float]:
        return self.embed_sync(text)

    def embed_sync(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in re.findall(r"\w+", text.casefold()):
            if len(token) < 3:
                continue
            bucket = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % self.dimensions
            vector[bucket] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    async def close(self) -> None:
        return None


def cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
