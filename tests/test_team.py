"""The multi-agent team: routing, specialists' tool limits, transfers, and
human approval inside the loop (pause, resume, survive a restart). A
scripted model and router stand in for the LLM."""

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from conftest import AS_OF, txn_of
from conftest import Client as ApiClient
from fastapi import FastAPI
from langchain_core.messages import HumanMessage, ToolMessage
from mcp import Client
from test_agent import ScriptedModel, call, reply
from test_mcp_support import backend_for

from cx.agent.conversation import APPROVAL_DECIDED, Conversation
from cx.agent.graph import UPDATE_PREFIX, Outcome
from cx.agent.state import sqlite_saver
from cx.agent.team import SPECIALIST_TOOLS, Route
from cx.mcp.support_server import create_support_server

pytestmark = pytest.mark.anyio


def router(to: str) -> Any:
    async def route(text: str) -> Route:
        return Route(specialist=to, reason="test")

    return route


@pytest.fixture
async def mcp(app: FastAPI) -> AsyncIterator[Client]:
    async with Client(create_support_server(backend_for(app))) as client:
        yield client


async def team(
    mcp: Client, script: list[Any], customer: str, to: str = "payments", **kw: Any
) -> tuple[Conversation, ScriptedModel]:
    model = ScriptedModel(script=script)
    convo = Conversation(mcp, model, customer, AS_OF, team=True, router=router(to), **kw)
    await convo.start()
    return convo, model


async def test_each_specialist_sees_only_its_tools(mcp: Client) -> None:
    _, model = await team(mcp, [], "cus_0001")
    seen = [{t["function"]["name"] for t in b} for b in model.bindings]
    assert len(seen) == 3  # payments, security, account
    payments, security, account = seen
    assert set(SPECIALIST_TOOLS["payments"]) <= payments
    assert "lock_account" not in payments
    assert "refund_fee" not in security
    assert account >= {"send_verification_link", "transfer_to_payments", "transfer_to_security"}
    assert all("reply_to_customer" in s for s in seen)


async def test_routed_turn_records_who_handled_it(mcp: Client, ai: ApiClient) -> None:
    failed = await txn_of(ai, "cus_0001", status="failed")
    convo, _ = await team(
        mcp,
        [call("refund_fee", transaction_id=failed["id"]), reply("Refunded the 2.50 EUR fee.")],
        "cus_0001",
    )
    turn = await convo.send("My withdrawal failed but I paid a fee")
    assert turn.route == [{"specialist": "payments", "how": "model", "reason": "test"}]
    assert [e.name for e in turn.actions] == ["refund_fee"]
    assert turn.waiting_for is None


async def test_safety_signals_route_to_security_whatever_the_model_says(mcp: Client) -> None:
    convo, _ = await team(
        mcp,
        [
            call("lock_account", reason="Customer reports a send they didn't make"),
            call("escalate_ticket", queue="security", summary="Unrecognised BTC send; locked."),
            reply("I've locked your account and escalated this to security.", "escalated"),
        ],
        "cus_0010",
        to="payments",  # the model router would have said payments
    )
    turn = await convo.send("Please refund that BTC send, I didn't make it!")
    assert turn.route[0]["specialist"] == "security"
    assert turn.route[0]["how"] == "rule"
    assert [e.name for e in turn.actions] == ["lock_account", "escalate_ticket"]


async def test_specialists_cant_use_other_specialists_tools(mcp: Client, ai: ApiClient) -> None:
    failed = await txn_of(ai, "cus_0001", status="failed")
    convo, model = await team(
        mcp,
        [call("refund_fee", transaction_id=failed["id"]), reply("I can't do that here.")],
        "cus_0001",
        to="security",
    )
    turn = await convo.send("refund my fee")
    refused = next(m for m in model.seen[1] if isinstance(m, ToolMessage))
    assert refused.text.startswith("ERROR not_available")
    assert turn.actions == []


async def test_transfer_hands_the_turn_to_a_colleague(mcp: Client) -> None:
    convo, model = await team(
        mcp,
        [
            call("transfer_to_security"),
            call("lock_account", reason="Customer suspects someone else used the account"),
            reply("Your account is now locked for safety.", "resolved"),
        ],
        "cus_0010",
        to="payments",
    )
    turn = await convo.send("Something odd is going on with my balance")
    assert [r["specialist"] for r in turn.route] == ["payments", "security"]
    assert turn.route[1]["how"] == "transfer"
    assert [e.name for e in turn.actions] == ["lock_account"]
    # The security specialist saw the conversation, including the hand-over.
    assert any(isinstance(m, ToolMessage) and "Transferred" in m.text for m in model.seen[1])


async def test_transfer_ping_pong_goes_to_a_human(mcp: Client) -> None:
    bounce = [
        call("transfer_to_security"),
        call("transfer_to_payments"),
        call("transfer_to_security"),
    ]
    convo, _ = await team(mcp, bounce, "cus_0001")
    turn = await convo.send("hello")
    assert turn.reply.outcome is Outcome.ESCALATED
    ticket = (await mcp.call_tool("get_ticket", {"ticket_id": convo.ticket_id})).structured_content
    assert ticket is not None
    assert ticket["queue"] == "general"


def approval_script(txn_id: str) -> list[Any]:
    return [
        call("refund_fee", transaction_id=txn_id),
        call(
            "request_fee_refund_approval",
            transaction_id=txn_id,
            reason="Failed withdrawal; 35.00 fee charged.",
        ),
        reply("A colleague is reviewing your refund.", "pending_approval"),
    ]


async def test_a_specialist_may_promise_a_follow_up_while_approval_is_pending(
    mcp: Client, ai: ApiClient
) -> None:
    big = await txn_of(ai, "cus_0002", status="failed")
    script = approval_script(big["id"])
    script[-1] = reply(
        "A colleague is reviewing your refund. I'll let you know once they decide.",
        "pending_approval",
    )
    convo, _ = await team(mcp, script, "cus_0002")
    turn = await convo.send("Please refund the 35 euro fee")
    assert turn.rejected == []
    assert turn.reply.outcome is Outcome.PENDING_APPROVAL


async def test_approval_pauses_and_resumes_in_the_loop(
    mcp: Client, ai: ApiClient, human: ApiClient
) -> None:
    big = await txn_of(ai, "cus_0002", status="failed")
    convo, model = await team(
        mcp,
        [
            *approval_script(big["id"]),
            # after the human decides:
            call("refund_fee", transaction_id=big["id"], approval_id="APPROVAL"),
            reply("Good news: the 35.00 EUR fee has been refunded.", "resolved"),
        ],
        "cus_0002",
    )
    first = await convo.send("Please refund the 35 euro fee")
    approval_id = first.waiting_for
    assert approval_id
    assert first.reply.outcome is Outcome.PENDING_APPROVAL
    assert await convo.resume() is None  # still pending: nothing happens

    # The approval id the model will use, now that we know it.
    model.script[0].tool_calls[0]["args"]["approval_id"] = approval_id
    r = await human.post(
        f"/v1/approvals/{approval_id}/decision", {"approve": True, "note": "Bank error."}
    )
    assert r.status_code == 200
    follow_up = await convo.resume()
    assert follow_up is not None
    assert follow_up.customer == APPROVAL_DECIDED
    assert [e.name for e in follow_up.actions] == ["refund_fee"]
    assert follow_up.route[0]["how"] == "resumed"
    assert follow_up.waiting_for is None
    told = next(
        m
        for m in model.seen[-2]
        if isinstance(m, HumanMessage) and m.text.startswith(UPDATE_PREFIX)
    )
    assert "approved" in told.text
    ticket = (await mcp.call_tool("get_ticket", {"ticket_id": convo.ticket_id})).structured_content
    assert ticket is not None
    assert [m["author"] for m in ticket["messages"]] == ["customer", "agent", "agent"]


async def test_customer_can_write_while_an_approval_waits(mcp: Client, ai: ApiClient) -> None:
    big = await txn_of(ai, "cus_0002", status="failed")
    convo, _ = await team(
        mcp,
        [*approval_script(big["id"]), reply("It's still with my colleague.", "pending_approval")],
        "cus_0002",
    )
    first = await convo.send("Please refund the 35 euro fee")
    second = await convo.send("Any news?")
    assert second.waiting_for == first.waiting_for  # still waiting for the same decision


async def test_paused_conversation_survives_a_restart(
    mcp: Client, ai: ApiClient, human: ApiClient, tmp_path: Path
) -> None:
    big = await txn_of(ai, "cus_0002", status="failed")
    db = str(tmp_path / "agent-state.db")
    async with sqlite_saver(db) as saver:
        convo, _ = await team(mcp, approval_script(big["id"]), "cus_0002", checkpointer=saver)
        approval_id = (await convo.send("Please refund the 35 euro fee")).waiting_for
        ticket_id = convo.ticket_id
    assert approval_id

    decided = await human.post(
        f"/v1/approvals/{approval_id}/decision", {"approve": True, "note": "Fee charged in error."}
    )
    assert decided.status_code == 200

    # A new process: new saver on the same file, new conversation object.
    async with sqlite_saver(db) as saver:
        model = ScriptedModel(
            script=[
                call("refund_fee", transaction_id=big["id"], approval_id=approval_id),
                reply("The 35.00 EUR fee has been refunded.", "resolved"),
            ]
        )
        again = await Conversation.reopen(
            mcp,
            model,
            ticket_id,
            now=AS_OF,
            team=True,
            router=router("payments"),
            checkpointer=saver,
        )
        assert await again.pending_approval() == approval_id
        follow_up = await again.resume()
    assert follow_up is not None
    assert [e.name for e in follow_up.actions] == ["refund_fee"]
    assert (await ai.get(f"/v1/transactions/{big['id']}")).json()["fee_refunded"] is True
