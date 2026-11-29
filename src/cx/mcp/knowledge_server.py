"""MCP server: search Acme Wallet's help centre and internal procedures.

    cx-mcp-knowledge            # Weaviate at CX_WEAVIATE_HOST:PORT, Ollama embeddings

Results carry a stable `source` id per section, which the agent cites and
the agent's grounding check verifies. Internal procedures are marked, so the
agent follows them without quoting them to customers.
"""

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, ToolAnnotations
from pydantic import BaseModel, Field

from cx.mcp.support_server import compact
from cx.rag.retriever import Retriever


class Source(BaseModel):
    source: str = Field(description="Cite this id.")
    title: str
    internal: bool = Field(description="Internal procedure: follow it, don't quote it.")
    text: str


class Results(BaseModel):
    results: list[Source]


def create_knowledge_server(
    retriever: Retriever,
    lifespan: Callable[[MCPServer[Any]], AbstractAsyncContextManager[None]] | None = None,
) -> MCPServer[Any]:
    mcp: MCPServer[Any] = MCPServer(
        "acme-knowledge",
        title="Acme Wallet help centre and procedures",
        instructions="Search before answering policy questions; cite the source ids you used.",
        version="0.4.0",
        lifespan=lifespan,
    )

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    async def search_help_center(
        query: Annotated[
            str,
            Field(
                min_length=3,
                max_length=300,
                description="What you need to know, in plain words, e.g. 'how long do bank "
                "withdrawals take'.",
            ),
        ],
        k: Annotated[int, Field(ge=1, le=8)] = 4,
        audience: Literal["all", "customer"] = "all",
    ) -> Annotated[CallToolResult, Results]:
        """Search Acme Wallet's help centre and internal procedures for policies,
        fees, timeframes and how-tos. Use it before answering any policy question."""
        audiences = ("customer",) if audience == "customer" else None
        hits = await retriever.search(query, k=k, audiences=audiences)
        return compact(
            Results(
                results=[
                    Source(
                        source=h.chunk.id,
                        title=h.chunk.heading,
                        internal=h.chunk.audience == "internal",
                        text=h.chunk.text,
                    )
                    for h in hits
                ]
            )
        )

    return mcp


def main() -> None:
    import os

    import weaviate

    from cx.rag.embed import OllamaEmbedder
    from cx.rag.store import WeaviateStore

    client = weaviate.use_async_with_local(
        host=os.environ.get("CX_WEAVIATE_HOST", "127.0.0.1"),
        port=int(os.environ.get("CX_WEAVIATE_PORT", "8090")),
        grpc_port=int(os.environ.get("CX_WEAVIATE_GRPC_PORT", "50051")),
        # The default start-up checks include a request to pypi.org for the latest
        # client version: an internet call we don't need, which failed a start-up
        # during a network blip. We check readiness ourselves instead.
        skip_init_checks=True,
    )
    embedder = OllamaEmbedder(url=os.environ.get("CX_OLLAMA_URL", "http://127.0.0.1:11434"))
    mode = os.environ.get("CX_RETRIEVAL_MODE", "vector")  # see docs/rag.md for why
    retriever = Retriever(WeaviateStore(client), embedder, mode=mode)  # type: ignore[arg-type]

    @asynccontextmanager
    async def lifespan(_: MCPServer[Any]) -> AsyncIterator[None]:
        await client.connect()
        if not await client.is_ready():
            raise RuntimeError("Weaviate is not ready; try `docker compose up -d weaviate`")
        await retriever.check_ready()  # an empty index must not look like "no answer"
        try:
            yield
        finally:
            await client.close()
            await embedder.aclose()

    create_knowledge_server(retriever, lifespan).run("stdio")


if __name__ == "__main__":
    main()
