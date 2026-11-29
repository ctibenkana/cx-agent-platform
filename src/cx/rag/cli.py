"""cx-rag: build and query the knowledge index, and measure retrieval.

cx-rag index                       # embed data/ and upsert into Weaviate
cx-rag search "how long do withdrawals take"
cx-rag eval --out docs/rag-runs/retrieval.json
"""

import argparse
import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import weaviate

from cx.rag.corpus import DATA, load_chunks
from cx.rag.embed import OllamaEmbedder
from cx.rag.evaluate import CONFIGS, evaluate, load_cases
from cx.rag.retriever import Retriever
from cx.rag.store import WeaviateStore


@asynccontextmanager
async def open_retriever(alpha: float = 0.5) -> AsyncIterator[tuple[Retriever, WeaviateStore]]:
    host = os.environ.get("CX_WEAVIATE_HOST", "127.0.0.1")
    port = int(os.environ.get("CX_WEAVIATE_PORT", "8090"))
    grpc = int(os.environ.get("CX_WEAVIATE_GRPC_PORT", "50051"))
    embedder = OllamaEmbedder(url=os.environ.get("CX_OLLAMA_URL", "http://127.0.0.1:11434"))
    async with weaviate.use_async_with_local(
        host=host,
        port=port,
        grpc_port=grpc,
        skip_init_checks=True,  # no pypi.org call
    ) as client:
        if not await client.is_ready():
            raise weaviate.exceptions.WeaviateConnectionError("Weaviate is not ready")
        store = WeaviateStore(client)
        yield Retriever(store, embedder, alpha=alpha), store
    await embedder.aclose()


async def run(args: argparse.Namespace) -> None:
    async with open_retriever() as (retriever, store):
        if args.command == "index":
            await store.ensure_schema(recreate=args.recreate)
            chunks = load_chunks()
            written = await retriever.build(chunks)
            print(f"{len(chunks)} chunks, {written} written ({retriever.embedder.name})")
            # Every chunk must find itself by vector search, or the index is broken.
            retriever.mode = "vector"
            missing = await retriever.unfindable(chunks)
            print(f"self-check: {len(chunks) - len(missing)}/{len(chunks)} chunks find themselves")
            if len(missing) > len(chunks) // 10:
                sys.exit(f"cx-rag: index looks broken ({missing[:5]}...); try --recreate")
        elif args.command == "search":
            for h in await retriever.search(args.query, k=args.k, mode=args.mode):
                print(f"{h.score:.3f}  {h.chunk.id:55} [{h.chunk.audience}]")
        else:
            cases = load_cases()
            report = await evaluate(retriever, cases, CONFIGS)
            for name, m in report["summary"].items():
                print(
                    f"{name:14} recall@1 {m['recall@1']:.2f}  recall@3 {m['recall@3']:.2f}  "
                    f"MRR {m['mrr']:.2f}  misses@3 {m['misses@3']}"
                )
            if args.out:
                record: dict[str, Any] = {"embedder": retriever.embedder.name, **report}
                text = json.dumps(record, indent=1) + "\n"
                await asyncio.to_thread(Path(args.out).write_text, text)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="cx-rag", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    i = sub.add_parser("index", help=f"index {DATA}")
    i.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="hybrid")
    e = sub.add_parser("eval")
    e.add_argument("--out")
    try:
        asyncio.run(run(p.parse_args(argv)))
    except weaviate.exceptions.WeaviateConnectionError as err:
        sys.exit(f"cx-rag: can't reach Weaviate ({err}); try `docker compose up -d weaviate`")


if __name__ == "__main__":
    main()
