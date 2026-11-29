"""The support MCP server, driven through a real MCP client against the real
support API (in process)."""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from conftest import Client as ApiClient
from fastapi import FastAPI
from mcp import Client

from cx.mcp.backend_client import BackendClient
from cx.mcp.support_server import TOOLSETS, create_support_server

pytestmark = pytest.mark.anyio


def backend_for(app: FastAPI, transport: httpx.AsyncBaseTransport | None = None) -> BackendClient:
    http = httpx.AsyncClient(
        transport=transport or httpx.ASGITransport(app=app), base_url="http://test"
    )
    return BackendClient(http, "dev-ai-agent", backoff=0)


@pytest.fixture
async def tools(app: FastAPI) -> AsyncIterator[Client]:
    async with Client(create_support_server(backend_for(app))) as client:
        yield client


async def ok(client: Client, name: str, **args: Any) -> dict[str, Any]:
    r = await client.call_tool(name, args)
    assert not r.is_error, r.content
    assert r.structured_content is not None
    return dict(r.structured_content)


async def refused(client: Client, name: str, **args: Any) -> str:
    r = await client.call_tool(name, args)
    assert r.is_error, r.structured_content
    text: str = r.content[0].text  # type: ignore[union-attr]
    return text


# --- the tool surface ------------------------------------------------------------------


async def test_tool_surface_is_least_privilege_and_documented(tools: Client) -> None:
    listed = (await tools.list_tools()).tools
    names = {t.name for t in listed}
    assert names == {n for group in TOOLSETS.values() for n in group}
    # Human-only actions are not offered to AI agents at all.
    for forbidden in ("unlock", "two_factor", "decide", "audit"):
        assert not any(forbidden in n for n in names)
    for t in listed:
        assert t.description, t.name
        assert len(t.description) < 600, t.name
        assert t.output_schema is not None, t.name
        assert t.annotations is not None
        assert t.annotations.open_world_hint is False
        is_read = t.name.startswith(("get_", "find_", "search_"))
        assert t.annotations.read_only_hint is is_read, t.name
    # Tool definitions are sent with every model request: keep them small.
    definitions = json.dumps([t.model_dump(mode="json", exclude_none=True) for t in listed])
    assert len(definitions) < 40_000, len(definitions)


async def test_results_are_compact_text_and_full_structure(tools: Client) -> None:
    r = await tools.call_tool("get_customer_overview", {"customer_id": "cus_0001", "recent": 3})
    text: str = r.content[0].text  # type: ignore[union-attr]
    assert "\n" not in text
    assert "null" not in text
    data = r.structured_content
    assert data is not None
    assert data["customer"]["id"] == "cus_0001"
    assert len(data["recent_transactions"]) == 3
    assert json.loads(text)["customer"]["kyc_status"] == "verified"


async def test_invalid_arguments_are_rejected_before_the_backend(tools: Client) -> None:
    text = await refused(tools, "get_transaction", transaction_id="'; DROP TABLE x")
    assert "pattern" in text.lower() or "validation" in text.lower()


# --- procedures --------------------------------------------------------------------------


async def test_small_fee_refund(tools: Client) -> None:
    page = await ok(tools, "search_transactions", customer_id="cus_0001", status="failed")
    txn = page["transactions"][0]
    assert txn["fee"] == "2.50"
    credit = await ok(tools, "refund_fee", transaction_id=txn["id"])
    assert (credit["amount"], credit["currency"]) == ("2.50", "EUR")
    again = await refused(tools, "refund_fee", transaction_id=txn["id"])
    assert "already_refunded" in again


async def test_large_fee_refund_with_human_approval(tools: Client, human: ApiClient) -> None:
    page = await ok(tools, "search_transactions", customer_id="cus_0002", status="failed")
    txn_id = page["transactions"][0]["id"]

    text = await refused(tools, "refund_fee", transaction_id=txn_id)
    assert "approval_required" in text
    assert txn_id in text

    approval = await ok(
        tools,
        "request_fee_refund_approval",
        customer_id="cus_0002",
        transaction_id=txn_id,
        reason="International withdrawal failed on a name mismatch; 35.00 fee was charged.",
    )
    assert approval["status"] == "pending"
    pending = await refused(
        tools, "refund_fee", transaction_id=txn_id, approval_id=approval["approval_id"]
    )
    assert "approval_pending" in pending

    # A human decides through their own console (not through MCP).
    r = await human.post(
        f"/v1/approvals/{approval['approval_id']}/decision",
        {"approve": True, "note": "Fee charged in error."},
    )
    assert r.status_code == 200
    assert (await ok(tools, "get_approval", approval_id=approval["approval_id"]))["status"] == (
        "approved"
    )
    credit = await ok(
        tools, "refund_fee", transaction_id=txn_id, approval_id=approval["approval_id"]
    )
    assert credit["amount"] == "35.00"


async def test_goodwill_credit_needs_approval(tools: Client, human: ApiClient) -> None:
    args = {
        "customer_id": "cus_0002",
        "amount": "10.00",
        "currency": "EUR",
        "reason": "We took 5 days to answer.",
    }
    approval = await ok(tools, "request_goodwill_credit_approval", **args)
    await human.post(
        f"/v1/approvals/{approval['approval_id']}/decision", {"approve": True, "note": "Agreed."}
    )
    credit = await ok(tools, "issue_goodwill_credit", **args, approval_id=approval["approval_id"])
    assert credit["amount"] == "10.00"


async def test_refusals_tell_the_model_what_to_do(tools: Client) -> None:
    page = await ok(tools, "search_transactions", customer_id="cus_0005", type="crypto_send")
    text = await refused(
        tools,
        "open_card_dispute",
        transaction_id=page["transactions"][0]["id"],
        reason="Sent to the wrong address",
    )
    assert "irreversible" in text
    assert "security" in text


async def test_compliance_hold_reason_never_reaches_the_model(tools: Client) -> None:
    r = await tools.call_tool(
        "search_transactions", {"customer_id": "cus_0007", "status": "on_hold"}
    )
    assert r.structured_content is not None
    held = r.structured_content["transactions"][0]
    assert "hold_reason" not in held
    assert "source-of-funds" not in r.content[0].text  # type: ignore[union-attr]
    text = await refused(tools, "cancel_withdrawal", transaction_id=held["id"])
    assert "under_review" in text
    assert "compliance" in text


async def test_takeover_procedure(tools: Client) -> None:
    ticket = await ok(
        tools, "create_ticket", customer_id="cus_0010", subject="BTC send I didn't make"
    )
    await ok(
        tools,
        "add_ticket_message",
        ticket_id=ticket["id"],
        author="customer",
        body="There's a BTC send 2 hours ago that I didn't make!",
    )
    locked = await ok(
        tools,
        "lock_account",
        customer_id="cus_0010",
        reason="Customer reports a BTC send they didn't make",
    )
    assert locked["account_status"] == "locked"
    escalated = await ok(
        tools,
        "escalate_ticket",
        ticket_id=ticket["id"],
        queue="security",
        summary="Customer reports an unrecognised BTC send 2h ago. Account locked.",
    )
    assert (escalated["status"], escalated["queue"]) == ("escalated", "security")
    assert [m["author"] for m in escalated["messages"]] == ["customer"]


# --- retries ---------------------------------------------------------------------------


class LoseFirstResponse(httpx.AsyncBaseTransport):
    """Delivers the first write to the backend, then drops its response as if
    the connection timed out: the worst case for retries."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self.inner = inner
        self.dropped = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.inner.handle_async_request(request)
        if request.method == "POST" and not self.dropped:
            self.dropped += 1
            await response.aread()
            raise httpx.ReadTimeout("simulated timeout after the backend acted", request=request)
        return response


async def test_retry_after_lost_response_refunds_once(app: FastAPI, human: ApiClient) -> None:
    flaky = LoseFirstResponse(httpx.ASGITransport(app=app))
    async with Client(create_support_server(backend_for(app, flaky))) as tools:
        page = await ok(tools, "search_transactions", customer_id="cus_0001", status="failed")
        credit = await ok(tools, "refund_fee", transaction_id=page["transactions"][0]["id"])
    assert flaky.dropped == 1
    audit = (await human.get("/v1/audit", customer_id="cus_0001")).json()
    refunds = [e for e in audit if e["action"] == "fee_refund"]
    assert len(refunds) == 1
    assert refunds[0]["details"]["credit_id"] == credit["credit_transaction_id"]
