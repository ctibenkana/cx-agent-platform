"""Retrieval = embed the question, search the store."""

from dataclasses import dataclass

from cx.rag.corpus import Chunk
from cx.rag.embed import Embedder
from cx.rag.store import Hit, Mode, Store


@dataclass
class Retriever:
    store: Store
    embedder: Embedder
    mode: Mode = "hybrid"
    alpha: float = 0.5

    async def build(self, chunks: list[Chunk]) -> int:
        vectors = await self.embedder.embed_documents([c.for_embedding() for c in chunks])
        return await self.store.index(chunks, vectors)

    async def search(
        self,
        query: str,
        k: int = 4,
        audiences: tuple[str, ...] | None = None,
        mode: Mode | None = None,
        alpha: float | None = None,
    ) -> list[Hit]:
        mode = mode or self.mode
        vector = [] if mode == "bm25" else await self.embedder.embed_query(query)
        return await self.store.search(
            query, vector, k, mode, self.alpha if alpha is None else alpha, audiences
        )
