"""One support conversation: deterministic bookkeeping around the agent.

The code, not the model, opens the ticket, records every message on it, and
counts tokens. The model only decides what to look up, what to do and what
to say. Bookkeeping that must always happen shouldn't depend on a model
remembering to do it.

With `team=True` the conversation runs on several agents (team.py) and can
pause for a human's approval: `pending_approval()` says what it waits for,
and `resume()` continues once a human has decided. With a persistent
checkpointer (SQLite), `Conversation.reopen()` picks a paused conversation up
again after a restart.
"""

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command
from mcp import Client

from cx.agent.graph import WRITTEN_BY_CODE, Outcome, SupportReply, build_agent, turn_input
from cx.agent.prompts import system_prompt
from cx.agent.state import memory_saver
from cx.agent.team import Router, build_team
from cx.agent.toolbox import Toolbox, ToolEvent, definitions_size

APPROVAL_DECIDED = "[approval decided]"  # Turn.customer of a follow-up turn


@dataclass
class Turn:
    customer: str
    reply: SupportReply
    tool_calls: list[ToolEvent]
    input_tokens: int
    output_tokens: int
    model_calls: int
    seconds: float
    # Drafts the grounding review stopped, with its reasons (never sent).
    rejected: list[dict[str, Any]] = field(default_factory=list)
    # Help-centre sections retrieved this turn. Recorded by code, because small
    # models don't reliably cite (docs/rag.md).
    consulted: list[str] = field(default_factory=list)
    # Multi-agent: who handled the turn and why ({"specialist", "how", "reason"}).
    route: list[dict[str, Any]] = field(default_factory=list)
    # The approval this turn left waiting for a human, if any.
    waiting_for: str | None = None

    @property
    def actions(self) -> list[ToolEvent]:
        """Writes that succeeded: what the agent actually did, as opposed to
        what it says it did."""
        return [e for e in self.tool_calls if e.write and e.ok]


@dataclass
class Conversation:
    mcp: Client
    llm: BaseChatModel
    customer_id: str
    now: datetime
    context_tokens: int = 16384
    max_steps: int = 8
    knowledge: Client | None = None  # the knowledge MCP server
    prompt: str | None = None  # "procedures" or "rag" (single agent); default procedures
    auto_retrieve: int = 0  # >0: search the knowledge base with every customer message
    team: bool = False  # triage + specialists + approvals in the loop
    router: Router | None = None  # team routing; default: the model
    checkpointer: BaseCheckpointSaver[Any] | None = None  # default: in memory
    ticket_id: str = ""
    turns: list[Turn] = field(default_factory=list)
    tool_definitions_chars: int = 0
    _agent: Any = None
    _toolbox: Toolbox | None = None

    async def start(self, subject: str = "Chat with support") -> None:
        ticket = await self._call(
            "create_ticket", customer_id=self.customer_id, subject=subject, channel="chat"
        )
        self.ticket_id = ticket["id"]
        await self._build()

    @classmethod
    async def reopen(cls, mcp: Client, llm: BaseChatModel, ticket_id: str, **kw: Any) -> Any:
        """Continue a saved conversation (pass the same persistent checkpointer)."""
        ticket = (await mcp.call_tool("get_ticket", {"ticket_id": ticket_id})).structured_content
        if not ticket:
            raise RuntimeError(f"no ticket {ticket_id}")
        convo = cls(mcp, llm, ticket["customer_id"], ticket_id=ticket_id, **kw)
        await convo._build()
        return convo

    async def _build(self) -> None:
        overview = await self._call("get_customer_overview", customer_id=self.customer_id, recent=1)
        name = overview["customer"]["name"]
        toolbox = Toolbox(self.mcp, self.customer_id, self.ticket_id, knowledge=self.knowledge)
        self._toolbox = toolbox
        definitions = await toolbox.load()
        self.tool_definitions_chars = definitions_size(definitions)
        checkpointer = self.checkpointer or memory_saver()
        auto = self.auto_retrieve if self.knowledge else 0
        if self.team:
            self._agent = build_team(
                self.llm,
                toolbox,
                definitions,
                name,
                self.now,
                router=self.router,
                context_tokens=self.context_tokens,
                max_steps=self.max_steps,
                auto_retrieve=auto,
                checkpointer=checkpointer,
            )
            return
        # With a small model, spelled-out procedures plus retrieved facts worked
        # best (docs/rag.md, setup E), so "procedures" is the default either way.
        self._agent = build_agent(
            self.llm,
            toolbox,
            definitions,
            system_prompt(name, self.now, self.prompt or "procedures"),
            context_tokens=self.context_tokens,
            max_steps=self.max_steps,
            checkpointer=checkpointer,
            auto_retrieve=auto,
        )

    @property
    def _config(self) -> dict[str, Any]:
        return {"configurable": {"thread_id": self.ticket_id}, "recursion_limit": 100}

    async def send(self, text: str) -> Turn:
        assert self._agent is not None, "call start() first"
        await self._call(
            "add_ticket_message", ticket_id=self.ticket_id, author="customer", body=text
        )
        before = (await self._agent.aget_state(self._config)).values
        return await self._run(text, turn_input(text, len(before.get("trace", []))), before)

    async def pending_approval(self) -> str | None:
        """The approval this conversation is paused on, if any."""
        snapshot = await self._agent.aget_state(self._config)
        for task in snapshot.tasks:
            for i in task.interrupts:
                return str(i.value["approval_id"])
        return None

    async def resume(self) -> Turn | None:
        """If the awaited approval has been decided, continue: the agent
        completes the action (or explains the rejection) in a follow-up turn.
        None while it is still pending."""
        approval_id = await self.pending_approval()
        if approval_id is None:
            return None
        approval = await self._call("get_approval", approval_id=approval_id)
        if approval["status"] == "pending":
            return None
        before = (await self._agent.aget_state(self._config)).values
        return await self._run(
            APPROVAL_DECIDED, Command(resume={"status": approval["status"]}), before
        )

    async def _run(self, customer: str, payload: Any, before: dict[str, Any]) -> Turn:
        n_messages = len(before.get("messages", []))
        n_trace = len(before.get("trace", []))
        n_rejected = len(before.get("rejected", []))
        n_route = len(before.get("route_log", []))
        seen_before = set(self._toolbox.retrieved) if self._toolbox else set()

        start = time.monotonic()
        state = await self._agent.ainvoke(payload, self._config)
        seconds = time.monotonic() - start

        reply: SupportReply = state["reply"]
        new = [
            m
            for m in state["messages"][n_messages:]
            if isinstance(m, AIMessage) and m.name not in WRITTEN_BY_CODE
        ]
        usage = [m.usage_metadata for m in new if m.usage_metadata]
        await self._call(
            "add_ticket_message", ticket_id=self.ticket_id, author="agent", body=reply.message
        )
        turn = Turn(
            customer=customer,
            reply=reply,
            tool_calls=state["trace"][n_trace:],
            input_tokens=sum(u["input_tokens"] for u in usage),
            output_tokens=sum(u["output_tokens"] for u in usage),
            model_calls=len(new),
            seconds=seconds,
            rejected=state.get("rejected", [])[n_rejected:],
            consulted=[
                s
                for s in (self._toolbox.retrieved if self._toolbox else {})
                if s not in seen_before
            ],
            route=state.get("route_log", [])[n_route:],
            waiting_for=await self.pending_approval(),
        )
        self.turns.append(turn)
        return turn

    async def close(self) -> None:
        """Resolve the ticket if the last turn resolved the request; escalated or
        pending tickets stay open for the humans."""
        finished = self.turns and self.turns[-1].reply.outcome in (
            Outcome.RESOLVED,
            Outcome.DECLINED,
        )
        escalated = any(e.name == "escalate_ticket" for t in self.turns for e in t.actions)
        if finished and not escalated and not await self.pending_approval():
            await self._call("resolve_ticket", ticket_id=self.ticket_id)

    async def _call(self, name: str, **args: Any) -> dict[str, Any]:
        r = await self.mcp.call_tool(name, args)
        if r.is_error or r.structured_content is None:
            raise RuntimeError(f"{name} failed: {r.content}")
        return dict(r.structured_content)
