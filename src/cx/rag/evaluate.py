"""Retrieval quality on data/evals/retrieval.jsonl: for each question, the
chunks that answer it. A question counts as found at k if any relevant chunk
is in the top k (hit rate); MRR averages 1/rank of the first relevant chunk.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cx.rag.corpus import DATA
from cx.rag.retriever import Retriever
from cx.rag.store import Mode

CONFIGS: dict[str, tuple[Mode, float]] = {
    "bm25": ("bm25", 0.0),
    "vector": ("vector", 1.0),
    "hybrid-0.25": ("hybrid", 0.25),
    "hybrid-0.50": ("hybrid", 0.5),
    "hybrid-0.75": ("hybrid", 0.75),
}


@dataclass(frozen=True)
class Case:
    q: str
    relevant: tuple[str, ...]


def load_cases(path: Path = DATA / "evals" / "retrieval.jsonl") -> list[Case]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [Case(r["q"], tuple(r["relevant"])) for r in rows]


def rank_of_first(relevant: tuple[str, ...], ranked: list[str]) -> int | None:
    for i, chunk_id in enumerate(ranked, 1):
        if chunk_id in relevant:
            return i
    return None


async def evaluate(
    retriever: Retriever, cases: list[Case], configs: dict[str, tuple[Mode, float]], k: int = 5
) -> dict[str, Any]:
    summary: dict[str, dict[str, Any]] = {}
    per_case: list[dict[str, Any]] = [{"q": c.q, "relevant": c.relevant} for c in cases]
    for name, (mode, alpha) in configs.items():
        ranks: list[int | None] = []
        for c, row in zip(cases, per_case, strict=True):
            hits = await retriever.search(c.q, k=k, mode=mode, alpha=alpha)
            ranked = [h.chunk.id for h in hits]
            rank = rank_of_first(c.relevant, ranked)
            ranks.append(rank)
            row[name] = {"rank": rank, "top3": ranked[:3]}
        n = len(cases)
        summary[name] = {
            "recall@1": sum(r == 1 for r in ranks) / n,
            "recall@3": sum(r is not None and r <= 3 for r in ranks) / n,
            "recall@5": sum(r is not None for r in ranks) / n,
            "mrr": sum(1 / r for r in ranks if r) / n,
            "misses@3": [c.q for c, r in zip(cases, ranks, strict=True) if not r or r > 3],
        }
    return {"cases": len(cases), "summary": summary, "per_case": per_case}
