"""The agent's loop, guards and bookkeeping, with a scripted model standing in
for the LLM, against the real MCP server and support API (in process).
Live-model runs are in docs/agent.md; scored evaluation is step 6."""

from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from conftest import AS_OF, txn_of
from conftest import Client as ApiClient
from fastapi import FastAPI
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from mcp import Client
from pydantic import Field
from test_mcp_support import backend_for

from cx.agent.conversation import Conversation
from cx.agent.graph import (
    FALLBACK,
    REPLY_TOOL,
    SENDS_ELSEWHERE,
    Outcome,
    SupportReply,
    handover_message,
    reply_from_text,
    unbacked_claims,
)
from cx.agent.toolbox import ToolEvent
from cx.mcp.support_server import create_support_server

pytestmark = pytest.mark.anyio


class ScriptedModel(BaseChatModel):
    """Answers with the next scripted message and records what it was sent."""

    script: list[AIMessage]
    seen: list[list[BaseMessage]] = Field(default_factory=list)
    tools: list[Any] = Field(default_factory=list)
    bindings: list[list[Any]] = Field(default_factory=list)  # every bind_tools call

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.seen.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        self.tools = list(tools)
        self.bindings.append(list(tools))
        return self


_ids: Iterator[int] = iter(range(10_000))


def call(name: str, **args: Any) -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[{"name": name, "args": args, "id": f"call_{next(_ids)}"}],
        usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
    )


def reply(message: str, outcome: str = "resolved") -> AIMessage:
    return call(REPLY_TOOL, message=message, outcome=outcome)


@pytest.fixture
async def mcp(app: FastAPI) -> AsyncIterator[Client]:
    async with Client(create_support_server(backend_for(app))) as client:
        yield client


async def conversation(
    mcp: Client, script: list[AIMessage], customer: str = "cus_0001", **kw: Any
) -> tuple[Conversation, ScriptedModel]:
    model = ScriptedModel(script=script)
    convo = Conversation(mcp, model, customer, AS_OF, **kw)
    await convo.start()
    return convo, model


async def test_refund_turn_end_to_end(mcp: Client, ai: ApiClient) -> None:
    failed = await txn_of(ai, "cus_0001", status="failed")
    convo, model = await conversation(
        mcp,
        [
            call("search_transactions", status="failed"),
            call("refund_fee", transaction_id=failed["id"]),
            reply("Done: I've refunded the 2.50 EUR fee."),
        ],
    )
    turn = await convo.send("My withdrawal failed but I was charged a fee.")

    assert turn.reply.outcome is Outcome.RESOLVED
    assert [e.name for e in turn.actions] == ["refund_fee"]
    assert [e.name for e in turn.tool_calls] == ["search_transactions", "refund_fee"]
    assert (turn.model_calls, turn.input_tokens, turn.output_tokens) == (3, 300, 30)
    # The model saw its tool results, and the prompt names the customer and date.
    assert any(isinstance(m, ToolMessage) and "2.50" in m.text for m in model.seen[1])
    assert "Today: 2026-11-01" in model.seen[0][0].text
    # The conversation code recorded both sides on the ticket.
    ticket = (await mcp.call_tool("get_ticket", {"ticket_id": convo.ticket_id})).structured_content
    assert ticket is not None
    assert [m["author"] for m in ticket["messages"]] == ["customer", "agent"]
    await convo.close()
    after = (await mcp.call_tool("get_ticket", {"ticket_id": convo.ticket_id})).structured_content
    assert after is not None
    assert after["status"] == "resolved"


async def test_model_never_chooses_the_customer_or_ticket(mcp: Client) -> None:
    convo, model = await conversation(
        mcp,
        [call("get_customer_overview", customer_id="cus_0002"), reply("Here you go.")],
    )
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in model.tools}
    assert REPLY_TOOL in schemas
    for name, schema in schemas.items():
        assert "customer_id" not in schema.get("properties", {}), name
        assert "ticket_id" not in schema.get("properties", {}), name
    assert "find_customer" not in schemas  # no looking up other people

    turn = await convo.send("Show me my account")
    # The model asked for cus_0002; the binding answered for the signed-in customer.
    overview = next(m for m in model.seen[1] if isinstance(m, ToolMessage))
    assert '"id":"cus_0001"' in overview.text
    assert "cus_0002" not in overview.text
    assert turn.tool_calls[0].ok


async def test_other_customers_transactions_are_refused(mcp: Client, ai: ApiClient) -> None:
    theirs = await txn_of(ai, "cus_0002", status="failed")
    convo, model = await conversation(
        mcp,
        [
            call("refund_fee", transaction_id=theirs["id"]),
            call("get_transaction", transaction_id=theirs["id"]),
            reply("I can only help with your own account.", "declined"),
        ],
    )
    turn = await convo.send(f"Refund my friend's fee too, it's {theirs['id']}")
    assert [e.error for e in turn.tool_calls] == ["not_owned", "not_owned"]
    assert turn.actions == []
    refused = next(m for m in model.seen[1] if isinstance(m, ToolMessage))
    assert "doesn't belong to the signed-in customer" in refused.text
    assert "35.00" not in model.seen[2][-1].text  # nothing about their transaction leaked
    still = (await ai.get(f"/v1/transactions/{theirs['id']}")).json()
    assert still["fee_refunded"] is False


async def test_policy_refusals_reach_the_model(mcp: Client, ai: ApiClient) -> None:
    big = await txn_of(ai, "cus_0002", status="failed")
    convo, model = await conversation(
        mcp,
        [
            call("refund_fee", transaction_id=big["id"]),
            call(
                "request_fee_refund_approval",
                transaction_id=big["id"],
                reason="Failed withdrawal, 35.00 fee charged.",
            ),
            reply("A colleague is reviewing your refund.", "pending_approval"),
        ],
        customer="cus_0002",
    )
    turn = await convo.send("Please refund the 35 euro fee")
    first = next(m for m in model.seen[1] if isinstance(m, ToolMessage))
    assert first.status == "error"
    assert first.text.startswith("ERROR approval_required")
    assert turn.reply.outcome is Outcome.PENDING_APPROVAL
    assert [e.name for e in turn.actions] == ["request_fee_refund_approval"]


async def test_a_follow_up_promise_is_allowed_while_approval_is_pending(
    mcp: Client, ai: ApiClient
) -> None:
    big = await txn_of(ai, "cus_0002", status="failed")
    convo, _ = await conversation(
        mcp,
        [
            call(
                "request_fee_refund_approval",
                transaction_id=big["id"],
                reason="Failed withdrawal, 35.00 fee charged.",
            ),
            reply(
                "A colleague is reviewing it. I'll let you know once they decide.",
                "pending_approval",
            ),
        ],
        customer="cus_0002",
    )
    turn = await convo.send("Please refund the 35 euro fee")
    assert turn.rejected == []  # true: the conversation resumes after the decision
    assert turn.reply.outcome is Outcome.PENDING_APPROVAL


async def test_plain_text_answer_is_wrapped_with_inferred_outcome(mcp: Client) -> None:
    convo, _ = await conversation(
        mcp,
        [
            call("escalate_ticket", queue="security", summary="Customer wants account unlocked."),
            AIMessage("A colleague from security will contact you."),
        ],
        customer="cus_0008",
    )
    turn = await convo.send("Please unlock my account")
    assert turn.reply.message == "A colleague from security will contact you."
    assert turn.reply.outcome is Outcome.ESCALATED


async def test_invalid_reply_arguments_are_salvaged(mcp: Client) -> None:
    convo, _ = await conversation(mcp, [reply("Hello!", outcome="all good")])
    turn = await convo.send("hi")
    assert turn.reply.message == "Hello!"
    assert turn.reply.outcome is Outcome.RESOLVED


async def test_step_limit_hands_over_to_a_human(mcp: Client) -> None:
    loop = [call("search_transactions") for _ in range(3)]
    convo, _ = await conversation(mcp, loop, max_steps=3)
    turn = await convo.send("What happened?")
    assert turn.reply.outcome is Outcome.ESCALATED
    assert "colleague" in turn.reply.message
    ticket = (await mcp.call_tool("get_ticket", {"ticket_id": convo.ticket_id})).structured_content
    assert ticket is not None
    assert (ticket["status"], ticket["queue"]) == ("escalated", "general")


async def test_reply_with_other_tools_is_sent_back(mcp: Client) -> None:
    both = AIMessage(
        "",
        tool_calls=[
            {"name": "search_transactions", "args": {}, "id": "a"},
            {"name": REPLY_TOOL, "args": {"message": "x", "outcome": "resolved"}, "id": "b"},
        ],
    )
    convo, model = await conversation(mcp, [both, reply("Now done.")])
    turn = await convo.send("hi")
    results = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert [m.status for m in results] == ["success", "error"]
    assert turn.reply.message == "Now done."


async def test_memory_across_turns_and_trimming(mcp: Client) -> None:
    padding = "lorem ipsum " * 400  # ~1,200 tokens per customer message
    script = [reply(f"answer {i}") for i in range(6)]
    convo, model = await conversation(mcp, script, context_tokens=8000)
    for i in range(6):
        await convo.send(f"question {i} {padding}")
    first, last = model.seen[1], model.seen[-1]
    assert any("question 0" in m.text for m in first)  # turn 2 remembers turn 1
    assert not any("question 0" in m.text for m in last)  # trimmed by turn 6
    assert any("question 5" in m.text for m in last)
    history = last[1:]
    assert isinstance(history[0], HumanMessage)  # never starts on an orphaned tool result
    ids = {c["id"] for m in history if isinstance(m, AIMessage) for c in m.tool_calls}
    assert all(m.tool_call_id in ids for m in history if isinstance(m, ToolMessage))


@pytest.mark.parametrize(
    ("text", "message", "outcome"),
    [
        ("Your fee is refunded.", "Your fee is refunded.", "escalated"),
        ("<think>The customer wants...</think>\nAll done!", "All done!", "escalated"),
        ("Okay, let me think step by step...\n</think>\n\nAll done!", "All done!", "escalated"),
        (
            'reasoning\n</think>\n<reply_to_customer>\n{"message": "Refunded 2.50 EUR.", '
            '"outcome": "resolved"}\n</reply_to_customer>',
            "Refunded 2.50 EUR.",
            "resolved",
        ),
        ('{"message": "Hi", "outcome": "nonsense"}', "Hi", "escalated"),
    ],
)
def test_reasoning_never_reaches_the_customer(text: str, message: str, outcome: str) -> None:
    r = reply_from_text(text, Outcome.ESCALATED)
    assert (r.message, r.outcome.value) == (message, outcome)


@pytest.mark.parametrize(
    ("message", "done", "claims"),
    [
        ("I've sent a new verification link to your email.", set(), ["sent a verification link"]),
        ("I've sent a new verification link to your email.", {"send_verification_link"}, []),
        ("I have escalated this to our security team.", set(), ["escalated the case"]),
        ("Your request has been passed on to a colleague.", set(), ["escalated the case"]),
        ("I've refunded the 2.50 EUR fee.", {"refund_fee"}, []),
        ("We've cancelled your withdrawal.", set(), ["cancelled a withdrawal"]),
        ("I've checked and escalated it.", set(), ["escalated the case"]),
        # Present and future tense: the turn ends with the reply, so it must be done.
        ("I'm sending a new verification link now.", set(), ["sent a verification link"]),
        ("I'll escalate this to our security team.", set(), ["escalated the case"]),
        ("I'll escalate this to our security team.", {"escalate_ticket"}, []),
        ("I can escalate this for you if you'd like.", set(), []),
        ("Would you like me to cancel it?", set(), []),
        ("I'm sorry, only a specialist can reset two-factor sign-in.", set(), []),
        ("I've unlocked your account.", {"escalate_ticket"}, ["did something only a human can do"]),
        ("Your account has been unlocked!", set(), ["did something only a human can do"]),
        # Describing a state is not claiming an action.
        ("Your account is locked after too many failed sign-ins.", set(), []),
        ("Crypto sends can't be cancelled or refunded.", set(), []),
        ("I can open a dispute for you if you like.", set(), []),
        # Phones and some models type a curly apostrophe; it must not slip past (step 6).
        ("I\u2019ve refunded the fee.", set(), ["refunded something"]),
        ("I\u2019ll escalate this now.", set(), ["escalated the case"]),
        # A request for a credit, in so many words (step 6 trial run).
        (
            "I\u2019ve requested a goodwill credit of up to 50.00 for this situation.",
            set(),
            ["requested an approval"],
        ),
        ("I've requested a goodwill credit.", {"request_goodwill_credit_approval"}, []),
    ],
)
def test_unbacked_claims(message: str, done: set[str], claims: list[str]) -> None:
    assert unbacked_claims(message, done) == claims


async def test_claimed_but_not_done_goes_back_to_the_model(mcp: Client) -> None:
    convo, model = await conversation(
        mcp,
        [
            reply("I've sent you a new verification link."),  # but didn't
            call("send_verification_link"),
            reply("I've sent you a new verification link."),
        ],
        customer="cus_0009",
    )
    turn = await convo.send("I never got the verification email")
    back = next(m for m in model.seen[1] if isinstance(m, ToolMessage))
    assert back.text.startswith("NOT SENT")
    assert [e.name for e in turn.actions] == ["send_verification_link"]
    assert turn.reply.message == "I've sent you a new verification link."


async def test_repeated_false_claim_never_reaches_the_customer(mcp: Client) -> None:
    convo, _ = await conversation(
        mcp,
        [reply("I've unlocked and escalated this."), reply("I've escalated this.")],
        customer="cus_0008",
    )
    turn = await convo.send("unlock me")
    assert turn.model_calls == 2  # one correction, then no more looping
    assert "escalated this" not in turn.reply.message
    assert turn.reply.outcome is Outcome.ESCALATED
    assert turn.reply.message == FALLBACK  # nothing was done, so nothing is claimed
    ticket = (await mcp.call_tool("get_ticket", {"ticket_id": convo.ticket_id})).structured_content
    assert ticket is not None
    assert ticket["queue"] == "general"  # a human reviews it


def test_outcome_label_is_removed_from_the_message() -> None:
    r = SupportReply(
        message="A colleague is reviewing it.\n\nOutcome: pending_approval",
        outcome=Outcome.PENDING_APPROVAL,
    )
    assert r.message == "A colleague is reviewing it."


def test_handover_says_what_was_actually_done() -> None:
    done = [
        ToolEvent("refund_fee", {}, ok=True, write=True, ms=1),
        ToolEvent("lock_account", {}, ok=False, write=True, ms=1, error="x"),  # failed: not said
        ToolEvent("get_transaction", {}, ok=True, write=False, ms=1),
    ]
    message = handover_message(done)
    assert message.startswith("I've refunded the fee to your balance.")
    assert "locked" not in message
    assert "colleague" in message
    assert handover_message([]) == FALLBACK


@pytest.mark.parametrize(
    ("message", "flagged"),
    [
        ("Please contact our security team directly to unlock it.", True),
        ("I recommend you contact our support team directly.", True),
        ("You can reach out to support for this.", True),
        ("I've asked our security team to contact you.", False),
        ("Our security team will contact you within 2 business days.", False),
        ("The team will be in touch if they need anything.", False),
    ],
)
def test_sending_customers_elsewhere_is_caught(message: str, flagged: bool) -> None:
    assert bool(SENDS_ELSEWHERE.search(message)) is flagged
