"""Retrieval = embed the question, search the store.

Plus self-checks, because an index can be broken while looking healthy: after
a Docker shutdown, Weaviate kept all 57 objects and reported its vector index
READY, yet vector search returned nothing. Searches "succeeded" with zero
results, and the agent honestly told customers it couldn't find anything.
Only an end-to-end search catches that, so we run one.
"""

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

    async def unfindable(self, chunks: list[Chunk], k: int = 3) -> list[str]:
        """Chunks that don't come back in the top k when searched for by their own
        text. On a healthy index this is empty (or nearly: duplicates exist)."""
        missing = []
        for c in chunks:
            hits = await self.search(c.for_embedding()[:300], k=k)
            if c.id not in {h.chunk.id for h in hits}:
                missing.append(c.id)
        return missing

    async def check_ready(self, probe: str = "how long do bank withdrawals take") -> None:
        """Fail loudly if a plain question finds nothing (an empty or broken index)."""
        if not await self.search(probe, k=1):
            raise RuntimeError(
                f"the knowledge index returned nothing for {probe!r} ({self.mode} search); "
                "rebuild it with `cx-rag index --recreate`"
            )
