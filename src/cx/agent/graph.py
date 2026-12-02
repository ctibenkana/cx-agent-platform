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
- Review before sending (grounding.py, unbacked_claims): a reply is sent back
  to the model once if it claims an action no tool call took, mentions a
  number nothing it was shown contains, or cites a source it didn't
  retrieve. A second failure is never sent: the ticket goes to a human
  (unknown citations are just dropped).
- Safety net: after max_steps tool rounds the agent stops, hands the ticket
  to a human and tells the customer so, instead of looping.
"""

import contextlib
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

from cx.agent.grounding import (
    discloses_review,
    neutral_team_names,
    unbacked_promises,
    ungrounded_durations,
    ungrounded_numbers,
    unknown_citations,
)
from cx.agent.toolbox import Toolbox, ToolEvent

REPLY_TOOL = "reply_to_customer"
TRANSFER_PREFIX = "transfer_to_"
CHECK_PREFIX = "[Automatic check, not from the customer] "
UPDATE_PREFIX = "[System update, not from the customer] "
NOT_FROM_CUSTOMER = (CHECK_PREFIX, UPDATE_PREFIX)
APPROVAL_TOOLS = frozenset({"request_fee_refund_approval", "request_goodwill_credit_approval"})
HANDOVER = "handover"  # name of the canned message written by code, not the model
AUTO_RETRIEVAL = "auto_retrieval"  # name of the search call made by code, not the model
WRITTEN_BY_CODE = frozenset({HANDOVER, AUTO_RETRIEVAL})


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
    sources: list[str] = Field(
        default_factory=list,
        description="Ids of the search_help_center results your answer relies on.",
    )

    @field_validator("message")
    @classmethod
    def _no_outcome_line(cls, v: str) -> str:
        """Small models sometimes repeat "Outcome: ..." inside the message."""
        return _OUTCOME_LINE.sub("", v).strip() or v


def reply_definition(require_sources: bool = False) -> dict[str, Any]:
    schema = SupportReply.model_json_schema()
    if require_sources:  # small models skip optional fields; an empty list is allowed
        schema["required"] = [*schema.get("required", []), "sources"]
    return {
        "type": "function",
        "function": {
            "name": REPLY_TOOL,
            "description": "Send your reply to the customer and end your turn. Call it alone, "
            "after the other tools you need have returned.",
            "parameters": schema,
        },
    }


REPLY_DEFINITION = reply_definition()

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
    checked: bool  # the review has sent a reply back once this turn
    rejected: Annotated[list[dict[str, Any]], operator.add]  # drafts the review stopped
    # Multi-agent (team.py); unused by a single agent.
    specialist: str | None  # who is handling the turn
    transfer: str | None  # set when a specialist hands the turn to another
    transfers: int  # hand-overs this turn
    pending_approval: str | None  # approval id a human must decide before we continue
    route_log: Annotated[list[dict[str, Any]], operator.add]  # who handled what, and why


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


# "I've", "we have just", "I'll", "I'm now", "I've checked and" ... then the verb.
# Present and future count too: the turn ends when the reply is sent, so
# "I'm sending you a link" or "I'll escalate this" must already be done.
_WE = (
    r"\b(?:i|we)(?:'ve| have|'ll| will|'m| am)?\s+(?:just\s+|now\s+|already\s+|also\s+)?"
    r"(?:going to\s+)?(?:\w+\s+and\s+)?"
)
# A phrase claiming an action, and the tools that would back it up.
CLAIMS: list[tuple[re.Pattern[str], frozenset[str], str]] = [
    (
        re.compile(_WE + r"(?:re)?sen(?:t|d|ding)\b.{0,60}\blink|\blink (?:has been|was) sent"),
        frozenset({"send_verification_link"}),
        "sent a verification link",
    ),
    (
        re.compile(
            _WE + r"refund(?:ed|ing)?\b|\b(?:has been|was) refunded|refund (?:has been|was) "
            r"(?:processed|issued|made)"
        ),
        frozenset({"refund_fee", "issue_goodwill_credit"}),
        "refunded something",
    ),
    (
        re.compile(
            _WE + r"(?:escalat(?:ed|e|ing)|pass(?:ed|ing)?|forward(?:ed|ing)?|hand(?:ed|ing)?|"
            r"refer(?:red|ring)?)\b|\b(?:has been|was) (?:escalated|passed on|forwarded|referred)"
        ),
        frozenset({"escalate_ticket"}),
        "escalated the case",
    ),
    (
        re.compile(_WE + r"lock(?:ed|ing)?\b"),
        frozenset({"lock_account"}),
        "locked the account",
    ),
    (
        re.compile(_WE + r"cancel+(?:ed|ing)?\b|withdrawal (?:has been|was|is now) cancel+ed"),
        frozenset({"cancel_withdrawal"}),
        "cancelled a withdrawal",
    ),
    (
        re.compile(
            _WE + r"(?:open|raise|file|start|submitt?)(?:ed|ing)? (?:a|the|your) dispute|"
            r"dispute (?:has been|was|is now) (?:opened|raised|filed)"
        ),
        frozenset({"open_card_dispute"}),
        "opened a dispute",
    ),
    (
        re.compile(
            _WE + r"(?:request|ask|submitt?)(?:ed|ing)?(?: for)?\b.{0,40}\b(?:approval|review|"
            r"credit|refund)"
        ),
        frozenset({"request_fee_refund_approval", "request_goodwill_credit_approval"}),
        "requested an approval",
    ),
    # Only humans can do these, so claiming one is always false.
    (
        re.compile(
            _WE + r"(?:unlock(?:ed|ing)?|reset(?:ting)? (?:your )?two-factor|"
            r"clos(?:ed|e|ing) your account)\b|account (?:has been|is now) unlocked"
        ),
        frozenset(),
        "did something only a human can do",
    ),
]


# "contact our security team", "reach out to support directly": customers have
# no way to do that (seen in step 4 and step 5 runs despite the prompt rule).
SENDS_ELSEWHERE = re.compile(
    r"\b(?:contact|reach out to|get in touch with|call|email|write to)\s+(?:our|the|acme)?\s*"
    r"(?:wallet\s+)?(?:\w+\s+)?(?:team|support|department|specialists?)\b(?!\s+(?:has|have|will))",
    re.I,
)


def unbacked_claims(message: str, done: set[str]) -> list[str]:
    """Actions the message says were taken that no successful tool call backs up."""
    # A curly apostrophe ("I\u2019ve refunded") let claims through until step 6.
    text = message.lower().replace("\u2019", "'")
    return [what for pattern, tools, what in CLAIMS if pattern.search(text) and not tools & done]


async def search_with_customer_message(
    toolbox: Toolbox, state: AgentState, k: int
) -> dict[str, Any]:
    """Search the knowledge base with the latest customer message, recorded as
    a (code-made) search call and its result."""
    question = next(m.text for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
    args = {"query": question[:300], "k": k}
    text, event = await toolbox.call("search_help_center", args)
    call_id = f"auto_{len(state['trace'])}"
    searched = AIMessage(
        "",
        name=AUTO_RETRIEVAL,
        tool_calls=[{"name": "search_help_center", "args": args, "id": call_id}],
    )
    status = "success" if event.ok else "error"
    found = ToolMessage(text, tool_call_id=call_id, status=status, name="search_help_center")
    return {"messages": [searched, found], "trace": [event]}


# What to tell the customer about each action that succeeded, when the model's
# own reply can't be sent. Fixed wording, so it can't be wrong about what happened.
DONE_SAYS = {
    "refund_fee": "I've refunded the fee to your balance.",
    "issue_goodwill_credit": "I've added the credit to your balance.",
    "cancel_withdrawal": "I've cancelled the withdrawal; the money is back in your balance.",
    "open_card_dispute": "I've opened a dispute for that card payment.",
    "lock_account": "I've locked your account to keep it safe.",
    "send_verification_link": "I've sent you a new identity-verification link by email.",
    "request_fee_refund_approval": "I've asked a colleague to review your refund.",
    "request_goodwill_credit_approval": "I've asked a colleague to review your request.",
}


def handover_message(done_this_turn: Sequence[ToolEvent]) -> str:
    """The fallback reply: what was actually done (from the trace), then the hand-over."""
    said = [DONE_SAYS[e.name] for e in done_this_turn if e.ok and e.name in DONE_SAYS]
    if not said:
        return FALLBACK
    return " ".join(dict.fromkeys(said)) + (
        " I've also asked a colleague to look at your conversation; they'll follow up if "
        "anything else is needed."
    )


async def hand_over_to_human(
    toolbox: Toolbox, reason: str, state: AgentState | None = None
) -> dict[str, Any]:
    """Stop, give the ticket to a human, and tell the customer what was done."""
    done = state["trace"][state.get("turn_start", 0) :] if state else []
    message = handover_message(done)
    _, event = await toolbox.call("escalate_ticket", {"queue": "general", "summary": reason})
    outcome = Outcome.ESCALATED
    return {
        "reply": SupportReply(message=message, outcome=outcome),
        "messages": [AIMessage(message, name=HANDOVER)],
        "trace": [event],
    }


def build_agent(
    llm: BaseChatModel,
    toolbox: Toolbox,
    tool_definitions: list[dict[str, Any]],
    system: str,
    *,
    context_tokens: int = 16384,
    max_steps: int = 8,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    auto_retrieve: int = 0,
    transfers: dict[str, str] | None = None,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """auto_retrieve > 0: before the model's first call in a turn, search the
    knowledge base with the customer's message and put the top results in
    front of the model, rather than relying on it to decide to search."""
    knowledge = "search_help_center" in {d["function"]["name"] for d in tool_definitions}
    # transfers: {"security": "account takeovers, scams, ..."}, one tool per colleague.
    transfer_definitions = [
        {
            "type": "function",
            "function": {
                "name": TRANSFER_PREFIX + who,
                "description": f"Hand this conversation to the {who} specialist ({scope}). "
                "Call it alone, instead of replying, when the request is theirs.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
        for who, scope in (transfers or {}).items()
    ]
    definitions = [
        *tool_definitions,
        *transfer_definitions,
        reply_definition(require_sources=knowledge),
    ]
    allowed = {d["function"]["name"] for d in tool_definitions}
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

    async def retrieve(state: AgentState) -> dict[str, Any]:
        return await search_with_customer_message(toolbox, state, auto_retrieve)

    def after_model(state: AgentState) -> str:
        last = state["messages"][-1]
        calls = last.tool_calls if isinstance(last, AIMessage) else []
        if not calls:
            return "plain_reply"
        if len(calls) == 1 and calls[0]["name"] == REPLY_TOOL:
            return "reply"
        if len(calls) == 1 and calls[0]["name"].startswith(TRANSFER_PREFIX) and transfers:
            return "transfer"
        return "tools"

    def transfer(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        call = last.tool_calls[0]
        who = call["name"].removeprefix(TRANSFER_PREFIX)
        if who not in (transfers or {}):
            back = ToolMessage(
                f"ERROR: no colleague called {who}.", tool_call_id=call["id"], status="error"
            )
            return {"messages": [back]}
        ack = ToolMessage(f"Transferred to {who}.", tool_call_id=call["id"], name=call["name"])
        return {"messages": [ack], "transfer": who}

    def after_transfer(state: AgentState) -> str:
        return END if state.get("transfer") else "model"

    async def run_tools(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        results: list[BaseMessage] = []
        events: list[ToolEvent] = []
        # Sequential on purpose: writes stay in the order the model chose.
        update: dict[str, Any] = {}
        for call in last.tool_calls:
            name = call["name"]
            if name == REPLY_TOOL or name.startswith(TRANSFER_PREFIX):
                text = f"ERROR: call {name} alone, after your other tools return."
                results.append(ToolMessage(text, tool_call_id=call["id"], status="error"))
                continue
            if name not in allowed:
                # Specialists see only their own tools; don't run another's.
                text = f"ERROR not_available: {name} isn't one of your tools."
                results.append(ToolMessage(text, tool_call_id=call["id"], status="error"))
                continue
            text, event = await toolbox.call(name, call["args"])
            events.append(event)
            status = "success" if event.ok else "error"
            results.append(ToolMessage(text, tool_call_id=call["id"], status=status, name=name))
            if event.ok and name in APPROVAL_TOOLS:
                with contextlib.suppress(ValueError, KeyError):
                    update["pending_approval"] = json.loads(text)["approval_id"]
        return {**update, "messages": results, "trace": events, "steps": state["steps"] + 1}

    def after_tools(state: AgentState) -> str:
        return "give_up" if state["steps"] >= max_steps else "model"

    def review(state: AgentState, candidate: SupportReply) -> tuple[list[str], list[str]]:
        """What's wrong with a reply: (problems that block it, unknown citations)."""
        done = {e.name for e in state["trace"] if e.ok and toolbox.is_write(e.name)}
        problems = [
            f"says you {c}, but no tool call did that"
            for c in unbacked_claims(candidate.message, done)
        ]
        # What the model was shown, from the saved history (so this still works
        # for a conversation reloaded after a restart).
        customer = [
            m.text
            for m in state["messages"]
            if isinstance(m, HumanMessage) and not m.text.startswith(NOT_FROM_CUSTOMER)
        ]
        results = [
            m for m in state["messages"] if isinstance(m, ToolMessage) and m.status != "error"
        ]
        shown = [system, *(m.text for m in results), *customer]
        invented = ungrounded_numbers(candidate.message, shown)
        if invented:
            problems.append(
                f"mentions {', '.join(invented)}, which no tool result, help-centre source "
                "or customer message gave you"
            )
        if SENDS_ELSEWHERE.search(candidate.message):
            problems.append(
                "tells the customer to contact a team, which customers can't do; if a team "
                "must act, call escalate_ticket yourself and say you have"
            )
        timeframes = ungrounded_durations(candidate.message, shown)
        if timeframes:
            problems.append(
                f"gives the timeframe {', '.join(timeframes)}, which no source gives you; only "
                "give timeframes from the help centre or your tools, otherwise give none"
            )
        promises = unbacked_promises(
            candidate.message, shown, awaiting_approval=bool(state.get("pending_approval"))
        )
        if promises:
            quoted = ", ".join(f'"{p}"' for p in promises)
            problems.append(
                f"promises what you can't do or don't know ({quoted}); you only reply in this "
                "chat and can't check back or update anyone later. Say what you did and who acts "
                "next, without promising a speed or a follow-up"
            )
        disclosed = discloses_review(candidate.message)
        if disclosed:
            problems.append(
                f"says who reviews or why ({', '.join(disclosed)}); say only that it is being "
                "reviewed as part of standard checks and that the team will contact them if "
                "they need anything"
            )
        return problems, unknown_citations(candidate.sources, retrieved_sources(results))

    async def hand_over(reason: str, state: AgentState) -> dict[str, Any]:
        return await hand_over_to_human(toolbox, reason, state)

    async def decide(
        state: AgentState, candidate: SupportReply
    ) -> tuple[SupportReply | None, dict[str, Any] | None, str]:
        """(reply to send, or None; state update instead; correction text)."""
        candidate = candidate.model_copy(update={"message": neutral_team_names(candidate.message)})
        problems, bad_sources = review(state, candidate)
        if bad_sources and not state.get("checked"):
            problems.append(
                f"cites {', '.join(bad_sources)}, which you didn't retrieve; cite only "
                "source ids returned by search_help_center"
            )
        if not problems:
            # Second time round, unknown citations are just dropped.
            kept = [c for c in candidate.sources if c not in bad_sources]
            return candidate.model_copy(update={"sources": kept}), None, ""
        rejected = [{"message": candidate.message, "problems": problems}]
        if not state.get("checked"):
            text = (
                "NOT SENT. Your message " + "; it ".join(problems) + ". Call the tools you need, "
                "or rewrite the message so it only states what tools and sources support (no "
                "made-up examples). Then call reply_to_customer again. Write the new message for "
                "the customer as if it were your first: don't mention this check, an error or a "
                "revision."
            )
            return None, {"checked": True, "rejected": rejected}, text
        # Still wrong after one correction: never send it to the customer.
        update = await hand_over(
            "The AI agent's reply failed its grounding checks twice ("
            + "; ".join(problems)
            + "). Please review the conversation.",
            state,
        )
        return None, {**update, "rejected": rejected}, ""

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
        ok, instead, correction = await decide(state, parsed)
        if ok is not None:
            # Answer the tool call so the history stays valid for the next turn.
            return {"reply": ok, "messages": [ToolMessage("Sent.", tool_call_id=call["id"])]}
        assert instead is not None
        if correction:
            back = ToolMessage(correction, tool_call_id=call["id"], status="error")
            return {**instead, "messages": [back]}
        # Answer the call so the history stays valid, then hand over.
        not_sent = ToolMessage("Not sent.", tool_call_id=call["id"], status="error")
        return {**instead, "messages": [not_sent, *instead["messages"]]}

    async def plain_reply(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        text = last.text if isinstance(last, AIMessage) else ""
        outcome = infer_outcome(state["trace"][state["turn_start"] :])
        ok, instead, correction = await decide(state, reply_from_text(text, outcome))
        if ok is not None:
            return {"reply": ok}
        assert instead is not None
        if correction:
            return {**instead, "messages": [HumanMessage(CHECK_PREFIX + correction)]}
        return instead

    def after_reply(state: AgentState) -> str:
        return END if state.get("reply") is not None else "model"

    async def give_up(state: AgentState) -> dict[str, Any]:
        return await hand_over(
            f"The AI agent stopped after {max_steps} tool rounds without finishing. "
            "Please review the conversation.",
            state,
        )

    g = StateGraph(AgentState)
    g.add_node("model", call_model)
    g.add_node("retrieve", retrieve)
    g.add_node("tools", run_tools)
    g.add_node("reply", reply)
    g.add_node("plain_reply", plain_reply)
    g.add_node("give_up", give_up)
    g.add_node("transfer", transfer)
    if auto_retrieve and knowledge:
        g.add_edge(START, "retrieve")
        g.add_edge("retrieve", "model")
    else:
        g.add_edge(START, "model")
    g.add_conditional_edges("model", after_model, ["tools", "reply", "plain_reply", "transfer"])
    g.add_conditional_edges("transfer", after_transfer, ["model", END])
    g.add_conditional_edges("tools", after_tools, ["model", "give_up"])
    for node in ("reply", "plain_reply"):
        g.add_conditional_edges(node, after_reply, ["model", END])
    g.add_edge("give_up", END)
    return g.compile(checkpointer=checkpointer)


def retrieved_sources(results: Sequence[ToolMessage]) -> list[str]:
    """Source ids from search_help_center results in the history."""
    ids: list[str] = []
    for m in results:
        if m.name == "search_help_center":
            with contextlib.suppress(ValueError, KeyError, TypeError):
                ids += [r["source"] for r in json.loads(m.text)["results"]]
    return ids


def turn_input(text: str, trace_length: int) -> dict[str, Any]:
    """A new customer message. pending_approval is left as it is: a decision
    still awaited survives the customer writing again."""
    return {
        "messages": [HumanMessage(text)],
        "steps": 0,
        "reply": None,
        "turn_start": trace_length,
        "checked": False,
        "transfer": None,
        "transfers": 0,
    }
