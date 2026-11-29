"""Text embedders. Production: nomic-embed-text v1.5 through a local Ollama
(free, and no customer text leaves the machine). Tests: a deterministic
hashing embedder, so the pipeline can be tested without any model."""

import hashlib
import math
import re
from typing import Protocol

import httpx


class Embedder(Protocol):
    name: str

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    """nomic-embed-text expects task prefixes on documents and queries."""

    def __init__(
        self,
        model: str = "nomic-embed-text:v1.5",
        url: str = "http://127.0.0.1:11434",
        batch: int = 16,
    ) -> None:
        self.name = f"ollama:{model}"
        self.model, self.batch = model, batch
        self._http = httpx.AsyncClient(base_url=url, timeout=120)

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            r = await self._http.post(
                "/api/embed", json={"model": self.model, "input": texts[i : i + self.batch]}
            )
            r.raise_for_status()
            out.extend(r.json()["embeddings"])
        return out

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed([f"search_document: {t}" for t in texts])

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([f"search_query: {text}"]))[0]

    async def aclose(self) -> None:
        await self._http.aclose()


class HashEmbedder:
    """Bag of words hashed into a fixed-size unit vector: lexical overlap only."""

    def __init__(self, dims: int = 256) -> None:
        self.name, self.dims = f"hash-{dims}", dims

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dims
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=4).digest(), "big")
            v[h % self.dims] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)
