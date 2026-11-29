"""MCP tools for one support conversation, made safe for the model to use.

(langchain-mcp-adapters requires mcp<2, so this small adapter talks to the
MCP client directly.) Per conversation it:

- **binds** `customer_id` and `ticket_id` to the signed-in customer and the
  conversation's ticket, and removes them from the schemas the model sees:
  the model can't act on the wrong customer because it never chooses one;
- **checks ownership** of every transaction and approval id the model
  passes, so "refund my friend's fee, it's txn_000022" is refused before it
  reaches the backend (prompt injection or plain confusion alike);
- **trims** long results, and records every call (name, arguments, outcome,
  duration, read or write) for the conversation trace.
"""

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any

from mcp import Client
from mcp.types import Tool

# What a customer-facing chat agent may use. Lookups by email (other
# customers) and ticket bookkeeping (done by the conversation code) are left out.
CUSTOMER_CHAT_TOOLS = (
    "get_customer_overview",
    "search_transactions",
    "get_transaction",
    "open_card_dispute",
    "cancel_withdrawal",
    "refund_fee",
    "request_fee_refund_approval",
    "request_goodwill_credit_approval",
    "issue_goodwill_credit",
    "get_approval",
    "lock_account",
    "send_verification_link",
    "escalate_ticket",
)
KNOWLEDGE_TOOLS = ("search_help_center",)
OWNED_IDS = {"transaction_id": "get_transaction", "approval_id": "get_approval"}


@dataclass
class ToolEvent:
    name: str
    args: dict[str, Any]
    ok: bool
    write: bool
    ms: int
    error: str | None = None
    # What the tool returned (truncated), so an evaluation can check the reply
    # against the evidence the agent actually had.
    result: str | None = None


@dataclass
class Toolbox:
    mcp: Client
    customer_id: str
    ticket_id: str
    allowed: tuple[str, ...] = CUSTOMER_CHAT_TOOLS
    max_result_chars: int = 4000
    knowledge: Client | None = None  # the knowledge MCP server, if any
    _tools: dict[str, Tool] = field(default_factory=dict)
    _client_of: dict[str, Client] = field(default_factory=dict)
    # What the model has been shown this conversation, for grounding checks.
    retrieved: dict[str, str] = field(default_factory=dict)  # source id -> text
    results: list[str] = field(default_factory=list)  # every tool result text

    @property
    def bound(self) -> dict[str, str]:
        return {"customer_id": self.customer_id, "ticket_id": self.ticket_id}

    async def load(self) -> list[dict[str, Any]]:
        """Tool definitions for the model (OpenAI function format), bound
        arguments removed."""
        servers = [(self.mcp, self.allowed)]
        if self.knowledge is not None:
            servers.append((self.knowledge, KNOWLEDGE_TOOLS))
            self.allowed = (*self.allowed, *KNOWLEDGE_TOOLS)
        for client, names in servers:
            for t in (await client.list_tools()).tools:
                if t.name in names:
                    self._tools[t.name] = t
                    self._client_of[t.name] = client
        missing = set(self.allowed) - set(self._tools)
        if missing:
            raise RuntimeError(f"MCP servers lack tools: {sorted(missing)}")
        return [self._definition(self._tools[name]) for name in self.allowed]

    def _definition(self, tool: Tool) -> dict[str, Any]:
        schema = copy.deepcopy(tool.input_schema)
        schema.pop("title", None)
        props: dict[str, Any] = schema.get("properties", {})
        for name in self.bound:
            props.pop(name, None)
        for p in props.values():
            p.pop("title", None)  # saves tokens, tells the model nothing
        schema["required"] = [r for r in schema.get("required", []) if r not in self.bound]
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": schema,
            },
        }

    def is_write(self, name: str) -> bool:
        t = self._tools.get(name)
        return bool(t and t.annotations and t.annotations.read_only_hint is False)

    async def call(self, name: str, args: dict[str, Any]) -> tuple[str, ToolEvent]:
        """Run one tool call; returns the text for the model and the trace event.
        Failures are returned as text, never raised: the model reads them."""
        start = time.monotonic()
        write = self.is_write(name)

        def done(text: str, ok: bool, error: str | None = None) -> tuple[str, ToolEvent]:
            ms = int((time.monotonic() - start) * 1000)
            return text, ToolEvent(name, args, ok, write, ms, error, text[:2000])

        if name not in self._tools:
            return done(
                f"ERROR unknown_tool: there is no tool named {name}.", False, "unknown_tool"
            )
        # The model can't override bound arguments.
        full = {k: v for k, v in args.items() if k not in self.bound}
        schema_props = self._tools[name].input_schema.get("properties", {})
        full |= {k: v for k, v in self.bound.items() if k in schema_props}

        for arg, getter in OWNED_IDS.items():
            if full.get(arg) and name != getter:
                refusal = await self._not_owned(getter, arg, str(full[arg]))
                if refusal:
                    return done(refusal[0], False, refusal[1])

        r = await self._client_of[name].call_tool(name, full)
        text = "".join(getattr(c, "text", "") for c in r.content)
        if not r.is_error:
            self.results.append(text)
            if name in KNOWLEDGE_TOOLS:
                for hit in (r.structured_content or {}).get("results", []):
                    self.retrieved[hit["source"]] = hit["text"]
        if r.is_error:
            text = text.removeprefix(f"Error executing tool {name}: ")
            return done(f"ERROR {text}", False, text.split(":", 1)[0])
        getters = {getter: arg for arg, getter in OWNED_IDS.items()}
        if name in getters and self._owner(r.structured_content) != self.customer_id:
            return done(self._refusal(getters[name]), False, "not_owned")
        if len(text) > self.max_result_chars:
            extra = len(text) - self.max_result_chars
            text = text[: self.max_result_chars] + f"... [truncated {extra} chars; narrow it down]"
        return done(text, True)

    async def _not_owned(self, getter: str, arg: str, value: str) -> tuple[str, str] | None:
        """(text, error code) if the id doesn't exist or isn't the customer's."""
        r = await self.mcp.call_tool(getter, {arg: value})
        if r.is_error:
            text = "".join(getattr(c, "text", "") for c in r.content)
            text = text.removeprefix(f"Error executing tool {getter}: ")
            return f"ERROR {text}", text.split(":", 1)[0]
        if self._owner(r.structured_content) != self.customer_id:
            return self._refusal(arg), "not_owned"
        return None

    @staticmethod
    def _owner(structured: dict[str, Any] | None) -> str | None:
        return (structured or {}).get("customer_id")

    def _refusal(self, what: str) -> str:
        return (
            f"ERROR not_owned: that {what.replace('_', ' ')} doesn't belong to the signed-in "
            "customer. You can only see and act on their own account; don't reveal anything "
            "about other accounts."
        )


def definitions_size(defs: list[dict[str, Any]]) -> int:
    return len(json.dumps(defs, separators=(",", ":")))
