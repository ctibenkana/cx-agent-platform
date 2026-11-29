"""One support conversation: deterministic bookkeeping around the agent.

The code, not the model, opens the ticket, records every message on it, and
counts tokens. The model only decides what to look up, what to do and what
to say. Bookkeeping that must always happen shouldn't depend on a model
remembering to do it.
"""

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from mcp import Client

from cx.agent.graph import WRITTEN_BY_CODE, Outcome, SupportReply, build_agent, turn_input
from cx.agent.prompts import system_prompt
from cx.agent.toolbox import Toolbox, ToolEvent, definitions_size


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
    prompt: str | None = None  # "procedures" or "rag"; default: rag if knowledge is set
    auto_retrieve: int = 0  # >0: search the knowledge base with every customer message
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
        overview = await self._call("get_customer_overview", customer_id=self.customer_id, recent=1)
        toolbox = Toolbox(self.mcp, self.customer_id, self.ticket_id, knowledge=self.knowledge)
        self._toolbox = toolbox
        # With a small model, spelled-out procedures plus retrieved facts worked
        # best (docs/rag.md, setup E), so "procedures" is the default either way.
        version = self.prompt or "procedures"
        definitions = await toolbox.load()
        self.tool_definitions_chars = definitions_size(definitions)
        self._agent = build_agent(
            self.llm,
            toolbox,
            definitions,
            system_prompt(overview["customer"]["name"], self.now, version),
            context_tokens=self.context_tokens,
            max_steps=self.max_steps,
            checkpointer=InMemorySaver(),
            auto_retrieve=self.auto_retrieve if self.knowledge else 0,
        )

    async def send(self, text: str) -> Turn:
        assert self._agent is not None, "call start() first"
        await self._call(
            "add_ticket_message", ticket_id=self.ticket_id, author="customer", body=text
        )
        config = {"configurable": {"thread_id": self.ticket_id}, "recursion_limit": 100}
        before = await self._agent.aget_state(config)
        n_messages = len(before.values.get("messages", []))
        n_trace = len(before.values.get("trace", []))
        n_rejected = len(before.values.get("rejected", []))
        seen_before = set(self._toolbox.retrieved) if self._toolbox else set()

        start = time.monotonic()
        state = await self._agent.ainvoke(turn_input(text, n_trace), config)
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
            customer=text,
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
        if finished and not escalated:
            await self._call("resolve_ticket", ticket_id=self.ticket_id)

    async def _call(self, name: str, **args: Any) -> dict[str, Any]:
        r = await self.mcp.call_tool(name, args)
        if r.is_error or r.structured_content is None:
            raise RuntimeError(f"{name} failed: {r.content}")
        return dict(r.structured_content)
