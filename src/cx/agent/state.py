"""Where conversation state is kept (LangGraph checkpointers).

Checkpoints hold our own types (the reply, the trace). They are deserialised
only from an explicit allowlist: a checkpoint can't make the process build
arbitrary classes (LangGraph warns about this, and will enforce it)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import aiosqlite
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from cx.agent.graph import Outcome, SupportReply
from cx.agent.toolbox import ToolEvent

SERDE = JsonPlusSerializer(allowed_msgpack_modules=[Outcome, SupportReply, ToolEvent])


def memory_saver() -> InMemorySaver:
    return InMemorySaver(serde=SERDE)


@asynccontextmanager
async def sqlite_saver(path: str) -> AsyncIterator[AsyncSqliteSaver]:
    """Durable state: a paused conversation survives a restart."""
    async with aiosqlite.connect(path) as conn:
        yield AsyncSqliteSaver(conn, serde=SERDE)
