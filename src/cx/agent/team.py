"""Several agents: triage, then a specialist per kind of request, with human
approval inside the loop.

    START -> [retrieve] -> triage -> payments | security | account
                                       |  transfer_to_X (at most 2 a turn)
                                       v
                          pending approval? -> wait_for_approval (interrupt)
                                                   | a human decides, later
                                                   v
                                         the same specialist follows up -> END

- Triage: safety signals ("didn't make", "hacked", "scam") route to security
  in code. Everything else is classified by the model into a fixed set of
  specialists (structured output), defaulting to account if that fails.
- Specialists are the step 4 agent (graph.build_agent) with only their own
  tools and procedures: smaller prompts, fewer tool definitions, and no tools
  outside their remit (enforced in code, not just left out of the prompt).
- Approvals: when a specialist requests one, the reply ("a colleague is
  reviewing it") goes out, and the graph pauses with interrupt(). The pause
  is saved by the checkpointer: with the SQLite one it survives a restart.
  When a human has decided, the conversation resumes in the same specialist,
  which completes the action (or explains a rejection) in a follow-up.
"""

import re
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from cx.agent.graph import (
    UPDATE_PREFIX,
    AgentState,
    build_agent,
    hand_over_to_human,
    search_with_customer_message,
)
from cx.agent.prompts import ROLES, specialist_system, with_context
from cx.agent.toolbox import Toolbox

Specialist = Literal["payments", "security", "account"]
SPECIALISTS: tuple[Specialist, ...] = ("payments", "security", "account")
MAX_TRANSFERS = 2

SPECIALIST_TOOLS: dict[str, tuple[str, ...]] = {
    "payments": (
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
        "escalate_ticket",
    ),
    "security": (
        "get_customer_overview",
        "search_transactions",
        "get_transaction",
        "lock_account",
        "escalate_ticket",
    ),
    "account": ("get_customer_overview", "send_verification_link", "escalate_ticket"),
}

# Words that mean the customer may be under attack. Routing these must not
# depend on a model's judgement.
SAFETY_SIGNALS = re.compile(
    r"\b(?:didn'?t make|did not make|wasn'?t me|not me|never made|hack(?:ed)?|scam(?:med)?|"
    r"stolen|unauthori[sz]ed|fraud|phish|someone (?:else )?(?:is )?(?:using|got into|logged))",
    re.I,
)

TRIAGE_PROMPT = (
    "You route customer-support messages for Acme Wallet, a fintech, to one specialist:\n"
    + "\n".join(f"- {name}: {role}" for name, role in ROLES.items())
    + "\nAnswer with the specialist and a short reason."
)


class Route(BaseModel):
    specialist: Specialist
    reason: str = Field(max_length=300)


Router = Callable[[str], Awaitable[Route]]


def model_router(llm: BaseChatModel) -> Router:
    try:
        structured = llm.with_structured_output(Route, method="json_schema")
    except (TypeError, NotImplementedError, ValueError):
        structured = llm.with_structured_output(Route)

    async def route(text: str) -> Route:
        try:
            out = await structured.ainvoke([SystemMessage(TRIAGE_PROMPT), HumanMessage(text)])
            return out if isinstance(out, Route) else Route.model_validate(out)
        except Exception:
            return Route(specialist="account", reason="the router failed; default")

    return route


def build_team(
    llm: BaseChatModel,
    toolbox: Toolbox,
    tool_definitions: list[dict[str, Any]],
    customer_name: str,
    now: Any,
    *,
    router: Router | None = None,
    context_tokens: int = 16384,
    max_steps: int = 8,
    auto_retrieve: int = 0,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    by_name = {d["function"]["name"]: d for d in tool_definitions}
    knowledge = "search_help_center" in by_name
    route_with = router or model_router(llm)

    specialists: dict[str, Any] = {}
    for name in SPECIALISTS:
        names = [*SPECIALIST_TOOLS[name], *(["search_help_center"] if knowledge else [])]
        specialists[name] = build_agent(
            llm,
            toolbox,
            [by_name[n] for n in names if n in by_name],
            with_context(specialist_system(name), customer_name, now),
            context_tokens=context_tokens,
            max_steps=max_steps,
            transfers={o: ROLES[o] for o in SPECIALISTS if o != name},
        )

    async def retrieve(state: AgentState) -> dict[str, Any]:
        return await search_with_customer_message(toolbox, state, auto_retrieve)

    async def triage(state: AgentState) -> dict[str, Any]:
        text = next(m.text for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
        signal = SAFETY_SIGNALS.search(text)
        if signal:
            route = Route(specialist="security", reason=f"safety signal {signal.group(0)!r}")
            how = "rule"
        else:
            route, how = await route_with(text), "model"
        entry = {"specialist": route.specialist, "how": how, "reason": route.reason}
        return {"specialist": route.specialist, "route_log": [entry]}

    def run(name: str) -> Any:  # a LangGraph node
        sub = specialists[name]

        async def node(state: AgentState) -> dict[str, Any]:
            # A compiled subgraph used directly as a node would return its whole
            # state, and the accumulating fields (trace, rejected) would be
            # counted twice. So run it, and pass on only what's new.
            out = await sub.ainvoke({**state, "transfer": None}, {"recursion_limit": 100})
            before: dict[str, Any] = dict(state)
            new = {
                key: list(out.get(key) or [])[len(before.get(key) or []) :]
                for key in ("messages", "trace", "rejected")
            }
            update: dict[str, Any] = {
                **new,
                "reply": out.get("reply"),
                "steps": out.get("steps", 0),
                "checked": out.get("checked", False),
                "pending_approval": out.get("pending_approval"),
                "transfer": out.get("transfer"),
            }
            if out.get("transfer"):
                update["transfers"] = state.get("transfers", 0) + 1
            return update

        return node

    def after_specialist(state: AgentState) -> str:
        if state.get("transfer"):
            return "too_many_transfers" if state["transfers"] > MAX_TRANSFERS else "transferred"
        if state.get("pending_approval") and state.get("reply") is not None:
            return "wait_for_approval"
        return END

    def transferred(state: AgentState) -> dict[str, Any]:
        to = state["transfer"]
        entry = {"specialist": to, "how": "transfer", "reason": f"from {state['specialist']}"}
        return {"specialist": to, "route_log": [entry]}

    async def too_many_transfers(state: AgentState) -> dict[str, Any]:
        return await hand_over_to_human(
            toolbox,
            f"The AI specialists handed this conversation back and forth {state['transfers']} "
            "times without answering. Please review it.",
            state,
        )

    def wait_for_approval(state: AgentState) -> dict[str, Any]:
        approval_id = state["pending_approval"]
        # Pauses here; resumed with Command(resume={"status": ...}) once decided.
        decision: dict[str, Any] = interrupt({"approval_id": approval_id})
        status = decision.get("status", "unknown")
        update = f"{UPDATE_PREFIX}A human reviewer has {status} approval {approval_id}. " + (
            f"Complete the action now, passing approval_id {approval_id}, then tell the "
            "customer it's done."
            if status == "approved"
            else "Tell the customer politely that the request wasn't approved, without "
            "quoting the reviewer's note, and offer what else you can do."
        )
        entry = {"specialist": state["specialist"], "how": "resumed", "reason": status}
        return {
            "messages": [HumanMessage(update)],
            "pending_approval": None,
            "reply": None,
            "steps": 0,
            "checked": False,
            "transfer": None,
            "transfers": 0,
            "turn_start": len(state["trace"]),
            "route_log": [entry],
        }

    def to_specialist(state: AgentState) -> str:
        return state["specialist"] or "account"

    g = StateGraph(AgentState)
    g.add_node("triage", triage)
    for name in SPECIALISTS:
        g.add_node(name, run(name))
    g.add_node("transferred", transferred)
    g.add_node("too_many_transfers", too_many_transfers)
    g.add_node("wait_for_approval", wait_for_approval)
    if auto_retrieve and knowledge:
        g.add_node("retrieve", retrieve)
        g.add_edge(START, "retrieve")
        g.add_edge("retrieve", "triage")
    else:
        g.add_edge(START, "triage")
    g.add_conditional_edges("triage", to_specialist, list(SPECIALISTS))
    for name in SPECIALISTS:
        g.add_conditional_edges(
            name,
            after_specialist,
            ["transferred", "too_many_transfers", "wait_for_approval", END],
        )
    g.add_conditional_edges("transferred", to_specialist, list(SPECIALISTS))
    g.add_conditional_edges("wait_for_approval", to_specialist, list(SPECIALISTS))
    g.add_edge("too_many_transfers", END)
    return g.compile(checkpointer=checkpointer)
