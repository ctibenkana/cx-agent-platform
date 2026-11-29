"""cx-web: a local console for the whole project.

- Chat: talk to the agent as a signed-in (fictional) customer, with what
  happened behind the scenes next to each reply: routing, tool calls,
  sources consulted, drafts the checks held back, tokens and time.
- Reviewer: the human approval queue. Deciding a request resumes the paused
  chat.
- Results: every recorded run from steps 3 to 5 and the retrieval
  evaluation. Replay opens any recorded conversation, with no model needed.

It is a development console: it binds to localhost, uses the dev tokens, and
has no login of its own. It is not for exposing to a network.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cx.agent.conversation import Conversation, Turn
from cx.agent.scenarios import SCENARIOS
from cx.web import runs

STATIC = Path(__file__).parent / "static"


class Reviewer(Protocol):
    async def pending(self) -> list[dict[str, Any]]: ...
    async def decide(self, approval_id: str, approve: bool, note: str) -> dict[str, Any]: ...


StartConversation = Callable[[str, bool], Awaitable[Conversation]]


@dataclass
class Services:
    start_conversation: StartConversation | None  # None: live chat unavailable
    reviewer: Reviewer | None
    agent_runs: Path = runs.AGENT_RUNS
    rag_runs: Path = runs.RAG_RUNS
    unavailable_reason: str = ""


@dataclass
class Session:
    conversation: Conversation
    customer_id: str
    team: bool
    turns: list[dict[str, Any]] = field(default_factory=list)


class NewChat(BaseModel):
    customer_id: str = Field(pattern=r"^cus_\d{4}$")
    team: bool = True


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class Decision(BaseModel):
    approve: bool
    note: str = Field(min_length=3, max_length=500)


def turn_json(turn: Turn) -> dict[str, Any]:
    d = asdict(turn)
    d["reply"] = turn.reply.model_dump()
    return d


def create_web_app(services: Services) -> FastAPI:
    app = FastAPI(title="Acme Wallet support console (fictional)", docs_url="/api/docs")
    sessions: dict[str, Session] = {}
    # One local model: run one agent turn at a time.
    model_lock = asyncio.Lock()

    def session(chat_id: str) -> Session:
        if chat_id not in sessions:
            raise HTTPException(404, f"no chat {chat_id}")
        return sessions[chat_id]

    def live() -> StartConversation:
        if services.start_conversation is None:
            raise HTTPException(503, services.unavailable_reason or "live chat is not available")
        return services.start_conversation

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        return {
            "live_chat": services.start_conversation is not None,
            "reason": services.unavailable_reason,
            "reviewer": services.reviewer is not None,
        }

    @app.get("/api/customers")
    async def customers() -> list[dict[str, str]]:
        """Scenario customers, each with the situation set up for them."""
        seen: dict[str, dict[str, str]] = {}
        for s in SCENARIOS:
            seen.setdefault(
                s.customer,
                {"id": s.customer, "scenario": s.id, "try": s.message, "notes": s.notes},
            )
        return list(seen.values())

    @app.post("/api/chats", status_code=201)
    async def new_chat(body: NewChat) -> dict[str, Any]:
        start = live()
        async with model_lock:
            convo = await start(body.customer_id, body.team)
        sessions[convo.ticket_id] = Session(convo, body.customer_id, body.team)
        return {"id": convo.ticket_id, "customer_id": body.customer_id, "team": body.team}

    @app.get("/api/chats/{chat_id}")
    async def get_chat(chat_id: str) -> dict[str, Any]:
        s = session(chat_id)
        return {
            "id": chat_id,
            "customer_id": s.customer_id,
            "team": s.team,
            "turns": s.turns,
            "waiting_for": await s.conversation.pending_approval(),
        }

    @app.post("/api/chats/{chat_id}/messages")
    async def send(chat_id: str, body: Message) -> dict[str, Any]:
        s = session(chat_id)
        async with model_lock:
            turn = await s.conversation.send(body.text)
        s.turns.append(turn_json(turn))
        return s.turns[-1]

    @app.post("/api/chats/{chat_id}/resume")
    async def resume(chat_id: str) -> dict[str, Any]:
        """Continue a paused chat if its approval has been decided."""
        s = session(chat_id)
        async with model_lock:
            turn = await s.conversation.resume()
        if turn is None:
            return {"resumed": False, "waiting_for": await s.conversation.pending_approval()}
        s.turns.append(turn_json(turn))
        return {"resumed": True, "turn": s.turns[-1]}

    @app.get("/api/approvals")
    async def approvals() -> list[dict[str, Any]]:
        if services.reviewer is None:
            raise HTTPException(503, "the reviewer console is not available")
        return await services.reviewer.pending()

    @app.post("/api/approvals/{approval_id}/decision")
    async def decide(approval_id: str, body: Decision) -> dict[str, Any]:
        if services.reviewer is None:
            raise HTTPException(503, "the reviewer console is not available")
        try:
            return await services.reviewer.decide(approval_id, body.approve, body.note)
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from None

    @app.get("/api/runs")
    async def list_runs() -> list[dict[str, Any]]:
        return runs.all_runs(services.agent_runs)

    @app.get("/api/runs/{name}/{scenario}")
    async def replay(name: str, scenario: str) -> dict[str, Any]:
        found = runs.replay(name, scenario, services.agent_runs)
        if found is None:
            raise HTTPException(404, "no such run or scenario")
        return found

    @app.get("/api/retrieval")
    async def retrieval() -> dict[str, Any]:
        found = runs.retrieval(services.rag_runs)
        if found is None:
            raise HTTPException(404, "no retrieval evaluation recorded")
        return found

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
