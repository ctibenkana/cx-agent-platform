"""cx-web: run the console on http://127.0.0.1:8300

    uv run cx-web --now 2026-11-01T12:00:00+00:00     # with a frozen-time backend

Live chat needs the support backend (CX_BACKEND_URL), Ollama and, for the
help centre, Weaviate. If any is missing, the console still serves Results and
Replay, and says why live chat is off.
"""

import argparse
import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI
from mcp import Client

from cx.agent.cli import knowledge_params, server_params
from cx.agent.conversation import Conversation
from cx.agent.human import ReviewerConsole
from cx.agent.models import DEFAULT_MODEL, make_chat_model
from cx.agent.state import sqlite_saver
from cx.web.app import Services, create_web_app

log = logging.getLogger("cx.web")


async def reachable(url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=3) as http:
            return (await http.get(url)).is_success
    except httpx.HTTPError:
        return False


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="cx-web", description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8300)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--now", help="the backend's time, if it is frozen (--freeze-time)")
    p.add_argument("--state", default="cx-web-state.db", help="SQLite file for chat state")
    p.add_argument("--no-knowledge", dest="knowledge", action="store_false")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

    services = Services(start_conversation=None, reviewer=None)
    app = create_web_app(services)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            reviewer = ReviewerConsole()
            stack.push_async_callback(reviewer.aclose)
            services.reviewer = reviewer
            backend = await reachable("http://127.0.0.1:8100/healthz")
            ollama = await reachable("http://127.0.0.1:11434/api/version")
            if not (backend and ollama):
                missing = [n for n, ok in (("cx-backend", backend), ("Ollama", ollama)) if not ok]
                services.unavailable_reason = (
                    f"live chat is off: {' and '.join(missing)} not running. Results and "
                    "Replay still work."
                )
                log.warning(services.unavailable_reason)
                yield
                return
            mcp = await stack.enter_async_context(Client(server_params()))
            knowledge = None
            if args.knowledge:
                try:
                    knowledge = await stack.enter_async_context(Client(knowledge_params()))
                except Exception:
                    log.warning("knowledge server failed to start; chatting without it")
            saver = await stack.enter_async_context(sqlite_saver(args.state))
            llm = make_chat_model(args.model)
            now = datetime.fromisoformat(args.now) if args.now else datetime.now(UTC)

            async def start(customer_id: str, team: bool) -> Conversation:
                options: dict[str, Any] = {
                    "knowledge": knowledge,
                    "auto_retrieve": 3,
                    "team": team,
                    "checkpointer": saver,
                }
                convo = Conversation(mcp, llm, customer_id, now, **options)
                await convo.start(subject="Web console chat")
                return convo

            services.start_conversation = start
            log.info("live chat ready (%s, knowledge=%s)", args.model, knowledge is not None)
            yield

    app.router.lifespan_context = lifespan
    print(f"Acme Wallet console: http://127.0.0.1:{args.port}")
    config = uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning")
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(uvicorn.Server(config).serve())


if __name__ == "__main__":
    main()
