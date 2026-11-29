"""Chunk stores with keyword (BM25), vector and hybrid search.

WeaviateStore is the real one. MemoryStore implements the same search
(BM25, cosine similarity, and Weaviate's default hybrid fusion: each score
list scaled to 0..1, then combined with weight `alpha` on the vector side)
for tests and for comparison.
"""

import math
import re
import uuid
from collections import Counter
from dataclasses import dataclass
from typing import Literal, Protocol

from weaviate import WeaviateAsyncClient
from weaviate.classes.config import Configure, DataType, Property, Tokenization, VectorDistances
from weaviate.classes.query import Filter, HybridFusion, MetadataQuery

from cx.rag.corpus import Chunk

Mode = Literal["bm25", "vector", "hybrid"]
NAMESPACE = uuid.UUID("6f1c2a8e-3d4b-4c5e-9a7f-1b2c3d4e5f60")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Store(Protocol):
    async def index(self, chunks: list[Chunk], vectors: list[list[float]]) -> int: ...
    async def search(
        self,
        query: str,
        vector: list[float],
        k: int = 4,
        mode: Mode = "hybrid",
        alpha: float = 0.5,
        audiences: tuple[str, ...] | None = None,
    ) -> list[Hit]: ...


# --- in memory ------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _scale(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    return {k: (v - lo) / (hi - lo) if hi > lo else 1.0 for k, v in scores.items()}


class MemoryStore:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, list[float]] = {}

    async def index(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        self._chunks = {c.id: c for c in chunks}
        self._vectors = {c.id: v for c, v in zip(chunks, vectors, strict=True)}
        docs = {c.id: _tokens(c.for_embedding()) for c in chunks}
        self._tf = {i: Counter(t) for i, t in docs.items()}
        self._len = {i: len(t) for i, t in docs.items()}
        self._avg = sum(self._len.values()) / max(1, len(docs))
        df: Counter[str] = Counter(w for t in docs.values() for w in set(t))
        n = len(docs)
        self._idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        return len(chunks)

    def _bm25(self, query: str, ids: list[str]) -> dict[str, float]:
        q = _tokens(query)
        out: dict[str, float] = {}
        for i in ids:
            tf, dl = self._tf[i], self._len[i]
            s = sum(
                self._idf.get(w, 0.0)
                * tf[w]
                * (self.k1 + 1)
                / (tf[w] + self.k1 * (1 - self.b + self.b * dl / self._avg))
                for w in q
                if w in tf
            )
            if s > 0:
                out[i] = s
        return out

    def _cosine(self, vector: list[float], ids: list[str]) -> dict[str, float]:
        def cos(a: list[float], b: list[float]) -> float:
            na = math.sqrt(sum(x * x for x in a)) or 1.0
            nb = math.sqrt(sum(x * x for x in b)) or 1.0
            return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)

        return {i: cos(vector, self._vectors[i]) for i in ids}

    async def search(
        self,
        query: str,
        vector: list[float],
        k: int = 4,
        mode: Mode = "hybrid",
        alpha: float = 0.5,
        audiences: tuple[str, ...] | None = None,
    ) -> list[Hit]:
        ids = [i for i, c in self._chunks.items() if not audiences or c.audience in audiences]
        if mode == "bm25":
            scores = self._bm25(query, ids)
        elif mode == "vector":
            scores = self._cosine(vector, ids)
        else:
            kw, vec = _scale(self._bm25(query, ids)), _scale(self._cosine(vector, ids))
            scores = {
                i: alpha * vec.get(i, 0.0) + (1 - alpha) * kw.get(i, 0.0) for i in kw.keys() | vec
            }
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [Hit(self._chunks[i], s) for i, s in ranked]


# --- Weaviate ---------------------------------------------------------------------------

_PROPS = ("chunk_id", "article_id", "title", "section", "audience", "text", "path")


class WeaviateStore:
    def __init__(self, client: WeaviateAsyncClient, collection: str = "HelpChunk") -> None:
        self.client, self.name = client, collection

    async def ensure_schema(self, recreate: bool = False) -> None:
        exists = await self.client.collections.exists(self.name)
        if exists and recreate:
            await self.client.collections.delete(self.name)
            exists = False
        if exists:
            return

        def text(name: str, *, search: bool) -> Property:
            # Ids and labels match exactly; prose is tokenised into words for BM25.
            return Property(
                name=name,
                data_type=DataType.TEXT,
                tokenization=Tokenization.WORD if search else Tokenization.FIELD,
                index_searchable=search,
                index_filterable=not search,
            )

        await self.client.collections.create(
            self.name,
            description="Help-centre and internal-procedure sections (Acme Wallet, fictional)",
            vector_config=Configure.Vectors.self_provided(
                vector_index_config=Configure.VectorIndex.hnsw(
                    distance_metric=VectorDistances.COSINE
                )
            ),
            properties=[
                text("chunk_id", search=False),
                text("article_id", search=False),
                text("title", search=True),
                text("section", search=True),
                text("audience", search=False),
                text("text", search=True),
                text("path", search=False),
                Property(name="content_hash", data_type=DataType.TEXT, index_searchable=False),
            ],
        )

    async def index(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        """Upsert by stable id and delete chunks that no longer exist. Returns
        how many objects were written."""
        col = self.client.collections.use(self.name)
        wanted = {uuid.uuid5(NAMESPACE, c.id): (c, v) for c, v in zip(chunks, vectors, strict=True)}
        existing: dict[uuid.UUID, str] = {}
        async for obj in col.iterator(return_properties=["content_hash"]):
            existing[obj.uuid] = str(obj.properties.get("content_hash"))
        stale = [u for u in existing if u not in wanted]
        if stale:
            await col.data.delete_many(where=Filter.by_id().contains_any(stale))
        from weaviate.classes.data import DataObject

        changed = [
            DataObject(
                uuid=u,
                properties={
                    **{p: getattr(c, "id" if p == "chunk_id" else p) for p in _PROPS},
                    "content_hash": c.content_hash,
                },
                vector=v,
            )
            for u, (c, v) in wanted.items()
            if existing.get(u) != c.content_hash
        ]
        if changed:
            result = await col.data.insert_many(changed)
            if result.has_errors:
                raise RuntimeError(f"Weaviate insert errors: {result.errors}")
        return len(changed)

    async def search(
        self,
        query: str,
        vector: list[float],
        k: int = 4,
        mode: Mode = "hybrid",
        alpha: float = 0.5,
        audiences: tuple[str, ...] | None = None,
    ) -> list[Hit]:
        col = self.client.collections.use(self.name)
        where = Filter.by_property("audience").contains_any(list(audiences)) if audiences else None
        meta = MetadataQuery(score=True, distance=True)
        fields = ["title^2", "section^2", "text"]
        if mode == "bm25":
            res = await col.query.bm25(
                query, query_properties=fields, limit=k, filters=where, return_metadata=meta
            )
        elif mode == "vector":
            res = await col.query.near_vector(vector, limit=k, filters=where, return_metadata=meta)
        else:
            res = await col.query.hybrid(
                query,
                vector=vector,
                alpha=alpha,
                query_properties=fields,
                fusion_type=HybridFusion.RELATIVE_SCORE,
                limit=k,
                filters=where,
                return_metadata=meta,
            )
        hits = []
        for o in res.objects:
            p = o.properties
            chunk = Chunk(
                **{
                    f: str(p[f if f != "id" else "chunk_id"])
                    for f in ("id", "article_id", "title", "section", "audience", "text", "path")
                }
            )
            if mode == "vector":
                score = 1 - float(o.metadata.distance or 0.0)
            else:
                score = float(o.metadata.score or 0.0)
            hits.append(Hit(chunk, score))
        return hits
