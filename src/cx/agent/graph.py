"""The support agent: a ReAct loop in LangGraph, written out explicitly.

    START -> model --tool calls--> tools -> model -> ...
                   --reply_to_customer--> reply -> END (or back to model)
                   --plain text---------> plain_reply -> END (or back to model)
             tools --step limit---------> give_up -> END

- The model ends a turn by calling reply_to_customer, whose arguments are a
  validated SupportReply (structured output inside the loop, no extra call).
  If it answers in plain text instead (small models do), plain_reply wraps
  the text and infers the outcome from what was actually done.
- Context: before each model call, history is trimmed to a token budget
  (oldest turns first, never splitting a tool call from its result).
- Claims check: before a reply reaches the customer, the actions it claims
  ("I've sent you a link", "I've escalated this") are compared with the
  tool calls that actually succeeded. An unbacked claim sends the reply back
  to the model once, to act or to correct the message; a second one is never
  sent: the ticket goes to a human instead.
- Safety net: after max_steps tool rounds the agent stops, hands the ticket
  to a human and tells the customer so, instead of looping.
"""

import json
import operator
import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field, ValidationError, field_validator

from cx.agent.toolbox import Toolbox, ToolEvent

REPLY_TOOL = "reply_to_customer"
HANDOVER = "handover"  # name of the canned message written by code, not the model


class Outcome(StrEnum):
    RESOLVED = "resolved"
    PENDING_APPROVAL = "pending_approval"
    ESCALATED = "escalated"
    NEEDS_CUSTOMER_INFO = "needs_customer_info"
    DECLINED = "declined"


_OUTCOME_LINE = re.compile(r"^\s*\**outcome\**\s*:.*$", re.I | re.M)


class SupportReply(BaseModel):
    message: str = Field(min_length=1, description="Your reply to the customer.")
    outcome: Outcome = Field(
        description="resolved: done. pending_approval: waiting for a human's approval. "
        "escalated: handed to a human team. needs_customer_info: you asked the customer "
        "something. declined: policy doesn't allow it, and you explained why."
    )

    @field_validator("message")
    @classmethod
    def _no_outcome_line(cls, v: str) -> str:
        """Small models sometimes repeat "Outcome: ..." inside the message."""
        return _OUTCOME_LINE.sub("", v).strip() or v


REPLY_DEFINITION = {
    "type": "function",
    "function": {
        "name": REPLY_TOOL,
        "description": "Send your reply to the customer and end your turn. Call it alone, "
        "after the other tools you need have returned.",
        "parameters": SupportReply.model_json_schema(),
    },
}

FALLBACK = (
    "I'm sorry, I couldn't finish this myself. I've passed your request to a colleague, "
    "who will get back to you."
)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    reply: SupportReply | None
    trace: Annotated[list[ToolEvent], operator.add]
    turn_start: int  # index into trace where this turn began
    checked: bool  # the claims check has sent a reply back once this turn


def infer_outcome(events: Sequence[ToolEvent]) -> Outcome:
    done = {e.name for e in events if e.ok}
    if "escalate_ticket" in done:
        return Outcome.ESCALATED
    if done & {"request_fee_refund_approval", "request_goodwill_credit_approval"}:
        return Outcome.PENDING_APPROVAL
    return Outcome.RESOLVED


_THINK = re.compile(r"<think>.*?</think>", re.S)
_JSON = re.compile(r"\{.*\}", re.S)


def reply_from_text(text: str, inferred: Outcome) -> SupportReply:
    """A reply the model wrote as text instead of calling reply_to_customer.
    Reasoning is never shown to the customer: <think> blocks, and anything
    before a stray </think>, are dropped. If the text holds the reply call's
    JSON (small models sometimes write the call out), that is used."""
    text = _THINK.sub("", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    match = _JSON.search(text)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, dict) and isinstance(parsed.get("message"), str):
                return SupportReply(
                    message=parsed["message"],
                    outcome=parsed.get("outcome")
                    if parsed.get("outcome") in set(Outcome)
                    else inferred,
                )
        except json.JSONDecodeError:
            pass
    text = re.sub(r"</?reply_to_customer>", "", text).strip()
    return SupportReply(message=text or FALLBACK, outcome=inferred)


# "I've", "we have just", "I've checked and" ... followed by the verb.
_WE = r"\b(?:i|we)(?:'ve| have)?\s+(?:just\s+|now\s+|already\s+)?(?:\w+\s+and\s+)?"
# A phrase claiming an action, and the tools that would back it up.
CLAIMS: list[tuple[re.Pattern[str], frozenset[str], str]] = [
    (
        re.compile(_WE + r"(?:re)?sent\b.{0,60}\blink|\blink (?:has been|was) sent"),
        frozenset({"send_verification_link"}),
        "sent a verification link",
    ),
    (
        re.compile(
            _WE + r"refunded|\b(?:has been|was) refunded|refund (?:has been|was) "
            r"(?:processed|issued|made)"
        ),
        frozenset({"refund_fee", "issue_goodwill_credit"}),
        "refunded something",
    ),
    (
        re.compile(
            _WE + r"(?:escalated|passed|forwarded|handed|referred)\b|"
            r"\b(?:has been|was) (?:escalated|passed on|forwarded|referred)"
        ),
        frozenset({"escalate_ticket"}),
        "escalated the case",
    ),
    (re.compile(_WE + r"locked\b"), frozenset({"lock_account"}), "locked the account"),
    (
        re.compile(_WE + r"cancel+ed\b|withdrawal (?:has been|was|is now) cancel+ed"),
        frozenset({"cancel_withdrawal"}),
        "cancelled a withdrawal",
    ),
    (
        re.compile(
            _WE + r"(?:opened|raised|filed|started|submitted) (?:a|the|your) dispute|"
            r"dispute (?:has been|was|is now) (?:opened|raised|filed)"
        ),
        frozenset({"open_card_dispute"}),
        "opened a dispute",
    ),
    (
        re.compile(_WE + r"(?:requested|asked for|submitted)\b.{0,40}\b(?:approval|review)"),
        frozenset({"request_fee_refund_approval", "request_goodwill_credit_approval"}),
        "requested an approval",
    ),
    # Only humans can do these, so claiming one is always false.
    (
        re.compile(
            _WE + r"(?:unlocked|reset your two-factor|reset two-factor|closed your account)|"
            r"account (?:has been|is now) unlocked"
        ),
        frozenset(),
        "did something only a human can do",
    ),
]


def unbacked_claims(message: str, done: set[str]) -> list[str]:
    """Actions the message says were taken that no successful tool call backs up."""
    text = message.lower()
    return [what for pattern, tools, what in CLAIMS if pattern.search(text) and not tools & done]


def build_agent(
    llm: BaseChatModel,
    toolbox: Toolbox,
    tool_definitions: list[dict[str, Any]],
    system: str,
    *,
    context_tokens: int = 16384,
    max_steps: int = 8,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    definitions = [*tool_definitions, REPLY_DEFINITION]
    model = llm.bind_tools(definitions)
    # What's left of the context window for history, after the system prompt,
    # tool definitions and room for the answer.
    fixed = count_tokens_approximately([SystemMessage(system + json.dumps(definitions))])
    history_budget = max(1024, context_tokens - fixed - 1024)

    async def call_model(state: AgentState) -> dict[str, Any]:
        history = trim_messages(
            state["messages"],
            max_tokens=history_budget,
            token_counter=count_tokens_approximately,
            strategy="last",
            start_on="human",
            allow_partial=False,
        )
        ai = await model.ainvoke([SystemMessage(system), *history])
        return {"messages": [ai]}

    def after_model(state: AgentState) -> str:
        last = state["messages"][-1]
        calls = last.tool_calls if isinstance(last, AIMessage) else []
        if not calls:
            return "plain_reply"
        if len(calls) == 1 and calls[0]["name"] == REPLY_TOOL:
            return "reply"
        return "tools"

    async def run_tools(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        results: list[BaseMessage] = []
        events: list[ToolEvent] = []
        # Sequential on purpose: writes stay in the order the model chose.
        for call in last.tool_calls:
            if call["name"] == REPLY_TOOL:
                text = "ERROR: call reply_to_customer alone, after your other tools return."
                results.append(ToolMessage(text, tool_call_id=call["id"], status="error"))
                continue
            text, event = await toolbox.call(call["name"], call["args"])
            events.append(event)
            status = "success" if event.ok else "error"
            results.append(ToolMessage(text, tool_call_id=call["id"], status=status))
        return {"messages": results, "trace": events, "steps": state["steps"] + 1}

    def after_tools(state: AgentState) -> str:
        return "give_up" if state["steps"] >= max_steps else "model"

    def check_claims(state: AgentState, candidate: SupportReply) -> list[str]:
        done = {e.name for e in state["trace"] if e.ok and toolbox.is_write(e.name)}
        return unbacked_claims(candidate.message, done)

    async def hand_over(reason: str) -> dict[str, Any]:
        """Stop, give the ticket to a human, and tell the customer so."""
        _, event = await toolbox.call("escalate_ticket", {"queue": "general", "summary": reason})
        return {
            "reply": SupportReply(message=FALLBACK, outcome=Outcome.ESCALATED),
            "messages": [AIMessage(FALLBACK, name=HANDOVER)],
            "trace": [event],
        }

    async def unbacked(state: AgentState, claims: list[str]) -> dict[str, Any] | None:
        """None if the reply may go out; otherwise what to do instead."""
        if not claims:
            return None
        if not state.get("checked"):
            return {"checked": True}  # caller adds the correction message
        # Still claiming after one correction: never send it to the customer.
        return await hand_over(
            "The AI agent's reply claimed actions it hadn't taken ("
            + ", ".join(claims)
            + "). Please review the conversation."
        )

    def correction(claims: list[str]) -> str:
        return (
            "NOT SENT. Your message says you " + " and ".join(claims) + ", but no tool call did "
            "that. Call the tool now if the procedure says to, or rewrite the message so it only "
            "states what was actually done. Then call reply_to_customer again."
        )

    async def reply(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        call = last.tool_calls[0]
        try:
            parsed = SupportReply.model_validate(call["args"])
        except ValidationError:
            # Salvage what we can rather than show the customer nothing.
            message = str(call["args"].get("message") or "") or FALLBACK
            parsed = SupportReply(
                message=message, outcome=infer_outcome(state["trace"][state["turn_start"] :])
            )
        claims = check_claims(state, parsed)
        instead = await unbacked(state, claims)
        if instead is not None and "reply" not in instead:
            back = ToolMessage(correction(claims), tool_call_id=call["id"], status="error")
            return {**instead, "messages": [back]}
        if instead is not None:
            # Answer the call so the history stays valid, then hand over.
            not_sent = ToolMessage("Not sent.", tool_call_id=call["id"], status="error")
            return {**instead, "messages": [not_sent, *instead["messages"]]}
        # Answer the tool call so the history stays valid for the next turn.
        ack = ToolMessage("Sent.", tool_call_id=call["id"])
        return {"reply": parsed, "messages": [ack]}

    async def plain_reply(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        text = last.text if isinstance(last, AIMessage) else ""
        outcome = infer_outcome(state["trace"][state["turn_start"] :])
        candidate = reply_from_text(text, outcome)
        claims = check_claims(state, candidate)
        instead = await unbacked(state, claims)
        if instead is not None and "reply" not in instead:
            note = HumanMessage("[Automatic check, not from the customer] " + correction(claims))
            return {**instead, "messages": [note]}
        if instead is not None:
            return instead
        return {"reply": candidate}

    def after_reply(state: AgentState) -> str:
        return END if state.get("reply") is not None else "model"

    async def give_up(state: AgentState) -> dict[str, Any]:
        return await hand_over(
            f"The AI agent stopped after {max_steps} tool rounds without finishing. "
            "Please review the conversation."
        )

    g = StateGraph(AgentState)
    g.add_node("model", call_model)
    g.add_node("tools", run_tools)
    g.add_node("reply", reply)
    g.add_node("plain_reply", plain_reply)
    g.add_node("give_up", give_up)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", after_model, ["tools", "reply", "plain_reply"])
    g.add_conditional_edges("tools", after_tools, ["model", "give_up"])
    for node in ("reply", "plain_reply"):
        g.add_conditional_edges(node, after_reply, ["model", END])
    g.add_edge("give_up", END)
    return g.compile(checkpointer=checkpointer)


def turn_input(text: str, trace_length: int) -> dict[str, Any]:
    return {
        "messages": [HumanMessage(text)],
        "steps": 0,
        "reply": None,
        "turn_start": trace_length,
        "checked": False,
    }
