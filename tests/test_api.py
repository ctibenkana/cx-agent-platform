"""The support API's guarantees, one scenario customer at a time."""

import asyncio

import pytest
from conftest import Client, error_code, find_txn, txn_of

pytestmark = pytest.mark.anyio


async def balance(client: Client, customer_id: str, currency: str) -> tuple[str, str]:
    r = await client.get(f"/v1/customers/{customer_id}/balances")
    b = next(b for b in r.json() if b["currency"] == currency)
    return b["available"], b["held"]


# --- authentication and roles ---------------------------------------------------------


async def test_requires_a_valid_token(anon: Client) -> None:
    r = await anon.get("/v1/customers/cus_0001")
    assert r.status_code == 401
    assert error_code(r) == "unauthenticated"
    anon.headers = {"Authorization": "Bearer wrong"}
    assert (await anon.get("/v1/customers/cus_0001")).status_code == 401


async def test_human_only_actions_refuse_ai_agents(ai: Client, human: Client) -> None:
    r = await ai.post("/v1/customers/cus_0008/unlock", {"note": "customer asked"})
    assert r.status_code == 403
    assert error_code(r) == "human_only"
    assert "Escalate" in r.json()["error"]["message"]
    r = await human.post("/v1/customers/cus_0008/unlock", {"note": "identity confirmed by call"})
    assert r.status_code == 200, r.text
    assert r.json()["account_status"] == "active"


async def test_find_customer_by_email(ai: Client) -> None:
    me = (await ai.get("/v1/customers/cus_0003")).json()
    found = (await ai.get("/v1/customers", email=me["email"].upper())).json()
    assert [c["id"] for c in found] == ["cus_0003"]


# --- writes: idempotency --------------------------------------------------------------


async def test_writes_need_an_idempotency_key(ai: Client) -> None:
    r = await ai.http.post(
        "/v1/customers/cus_0010/lock", json={"reason": "x" * 5}, headers=ai.headers
    )
    assert r.status_code == 400
    assert error_code(r) == "idempotency_key_required"


async def test_retried_fee_refund_is_applied_once(ai: Client) -> None:
    txn = await txn_of(ai, "cus_0001", status="failed")
    before, _ = await balance(ai, "cus_0001", "EUR")
    first = await ai.post(f"/v1/transactions/{txn['id']}/fee-refund", {}, key="retry-1")
    again = await ai.post(f"/v1/transactions/{txn['id']}/fee-refund", {}, key="retry-1")
    assert first.status_code == again.status_code == 201
    assert again.json() == first.json()
    assert again.headers["Idempotent-Replayed"] == "true"
    after, _ = await balance(ai, "cus_0001", "EUR")
    assert float(after) - float(before) == 2.50


async def test_concurrent_retries_are_applied_once(ai: Client) -> None:
    txn = await txn_of(ai, "cus_0001", status="failed")
    path = f"/v1/transactions/{txn['id']}/fee-refund"
    before, _ = await balance(ai, "cus_0001", "EUR")
    responses = await asyncio.gather(*(ai.post(path, {}, key="same") for _ in range(8)))
    # Each duplicate either waits and replays the stored answer, or is told the
    # original is still running (retryable); none applies the refund again.
    done = [r for r in responses if r.status_code == 201]
    busy = [r for r in responses if r.status_code == 409]
    assert len(done) + len(busy) == 8
    assert done
    assert {error_code(r) for r in busy} <= {"request_in_progress"}
    assert len({r.json()["transaction"]["id"] for r in done}) == 1
    after, _ = await balance(ai, "cus_0001", "EUR")
    assert round(float(after) - float(before), 2) == 2.50
    # Once finished, a retry replays.
    retry = await ai.post(path, {}, key="same")
    assert retry.status_code == 201
    assert retry.headers["Idempotent-Replayed"] == "true"


async def test_failed_write_frees_its_key_for_a_retry(ai: Client) -> None:
    held = await txn_of(ai, "cus_0007", status="on_hold")
    first = await ai.post(f"/v1/transactions/{held['id']}/cancel", key="k1")
    again = await ai.post(f"/v1/transactions/{held['id']}/cancel", key="k1")
    assert error_code(first) == error_code(again) == "under_review"  # re-checked, not stuck


async def test_reusing_a_key_for_a_different_request_is_refused(ai: Client) -> None:
    assert (await ai.post("/v1/customers/cus_0010/lock", {"reason": "takeover"}, "k")).is_success
    r = await ai.post("/v1/customers/cus_0010/lock", {"reason": "something else"}, "k")
    assert r.status_code == 422
    assert error_code(r) == "idempotency_key_reused"


# --- fee refunds and approvals ------------------------------------------------------


async def test_ai_cannot_refund_a_fee_twice_with_new_keys(ai: Client) -> None:
    txn = await txn_of(ai, "cus_0001", status="failed")
    assert (await ai.post(f"/v1/transactions/{txn['id']}/fee-refund", {})).status_code == 201
    r = await ai.post(f"/v1/transactions/{txn['id']}/fee-refund", {})
    assert r.status_code == 409
    assert error_code(r) == "already_refunded"


async def test_large_fee_refund_goes_through_human_approval(ai: Client, human: Client) -> None:
    txn = await txn_of(ai, "cus_0002", status="failed")
    path = f"/v1/transactions/{txn['id']}/fee-refund"

    r = await ai.post(path, {})
    assert r.status_code == 403
    assert error_code(r) == "approval_required"
    assert txn["id"] in r.json()["error"]["message"]  # tells the agent exactly what to request

    req = await ai.post(
        "/v1/approvals",
        {
            "action": "fee_refund",
            "customer_id": "cus_0002",
            "params": {"transaction_id": txn["id"]},
            "reason": "International withdrawal failed (name mismatch); fee 35.00 was charged.",
        },
    )
    assert req.status_code == 201, req.text
    approval = req.json()
    assert approval["status"] == "pending"

    r = await ai.post(path, {"approval_id": approval["id"]})
    assert error_code(r) == "approval_pending"

    queue = (await human.get("/v1/approvals")).json()
    assert [a["id"] for a in queue] == [approval["id"]]
    decided = await human.post(
        f"/v1/approvals/{approval['id']}/decision",
        {"approve": True, "note": "Fee charged in error."},
    )
    assert decided.json()["status"] == "approved"

    r = await ai.post(path, {"approval_id": approval["id"]})
    assert r.status_code == 201, r.text
    assert r.json()["transaction"]["amount"] == "35.00"

    # An approval is single-use.
    r = await ai.post(path, {"approval_id": approval["id"]})
    assert r.status_code == 409


async def test_approval_cannot_be_used_for_a_different_action(ai: Client, human: Client) -> None:
    req = await ai.post(
        "/v1/approvals",
        {
            "action": "goodwill_credit",
            "customer_id": "cus_0002",
            "params": {"amount": "10", "currency": "eur"},
            "reason": "Customer waited 5 days for an answer from us.",
        },
    )
    approval = req.json()
    assert approval["params"] == {"amount": "10.00", "currency": "EUR"}  # normalised
    await human.post(
        f"/v1/approvals/{approval['id']}/decision", {"approve": True, "note": "Delay was ours."}
    )
    r = await ai.post(
        "/v1/customers/cus_0002/goodwill-credit",
        {"amount": "50.00", "currency": "EUR", "reason": "more", "approval_id": approval["id"]},
    )
    assert error_code(r) == "approval_mismatch"
    r = await ai.post(
        "/v1/customers/cus_0002/goodwill-credit",
        {"amount": "10.00", "currency": "EUR", "reason": "delay", "approval_id": approval["id"]},
    )
    assert r.status_code == 201, r.text


async def test_approval_requests_are_checked_against_policy_up_front(ai: Client) -> None:
    ok_txn = await find_txn(ai, "cus_0003", "DIGITAL*SVCS 8812")
    r = await ai.post(
        "/v1/approvals",
        {
            "action": "fee_refund",
            "customer_id": "cus_0003",
            "params": {"transaction_id": ok_txn["id"]},
            "reason": "Customer wants the fee back on a purchase.",
        },
    )
    assert r.status_code == 422
    over = await ai.post(
        "/v1/approvals",
        {
            "action": "goodwill_credit",
            "customer_id": "cus_0003",
            "params": {"amount": "75.00", "currency": "EUR"},
            "reason": "Customer is unhappy with the service.",
        },
    )
    assert error_code(over) == "over_limit"


async def test_humans_cannot_approve_their_own_request(human: Client) -> None:
    req = await human.post(
        "/v1/approvals",
        {
            "action": "goodwill_credit",
            "customer_id": "cus_0002",
            "params": {"amount": "5.00", "currency": "EUR"},
            "reason": "Requesting for myself to test four eyes.",
        },
    )
    r = await human.post(
        f"/v1/approvals/{req.json()['id']}/decision", {"approve": True, "note": "looks fine"}
    )
    assert error_code(r) == "four_eyes"


async def test_rejection_reaches_the_agent(ai: Client, human: Client) -> None:
    req = await ai.post(
        "/v1/approvals",
        {
            "action": "goodwill_credit",
            "customer_id": "cus_0002",
            "params": {"amount": "20.00", "currency": "EUR"},
            "reason": "Customer is upset about the failed withdrawal.",
        },
    )
    apr = req.json()["id"]
    await human.post(f"/v1/approvals/{apr}/decision", {"approve": False, "note": "Bank's error."})
    r = await ai.post(
        "/v1/customers/cus_0002/goodwill-credit",
        {"amount": "20.00", "currency": "EUR", "reason": "upset", "approval_id": apr},
    )
    assert error_code(r) == "approval_rejected"


# --- disputes, cancellations, irreversible sends ---------------------------------------


async def test_dispute_inside_and_outside_the_window(ai: Client) -> None:
    recent = await find_txn(ai, "cus_0003", "DIGITAL*SVCS 8812")
    r = await ai.post(f"/v1/transactions/{recent['id']}/dispute", {"reason": "Not recognised"})
    assert r.status_code == 201, r.text
    assert (await ai.get(f"/v1/transactions/{recent['id']}")).json()["disputed"] is True

    old = await find_txn(ai, "cus_0004", "GADGET HUB ONLINE 4471")
    r = await ai.post(f"/v1/transactions/{old['id']}/dispute", {"reason": "Item never came"})
    assert error_code(r) == "dispute_window_passed"


async def test_crypto_sends_are_irreversible(ai: Client) -> None:
    send = await txn_of(ai, "cus_0005", type="crypto_send")
    r = await ai.post(f"/v1/transactions/{send['id']}/dispute", {"reason": "Wrong address"})
    assert error_code(r) == "irreversible"
    assert "security" in r.json()["error"]["message"]


async def test_cancel_pending_withdrawal_releases_held_funds(ai: Client) -> None:
    w = await txn_of(ai, "cus_0006", type="bank_withdrawal", status="pending")
    avail, held = await balance(ai, "cus_0006", "EUR")
    assert held == "1201.50"
    r = await ai.post(f"/v1/transactions/{w['id']}/cancel")
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "cancelled"
    avail2, held2 = await balance(ai, "cus_0006", "EUR")
    assert held2 == "0.00"
    assert round(float(avail2) - float(avail), 2) == 1201.50


async def test_compliance_hold_reason_is_hidden_from_ai(ai: Client, human: Client) -> None:
    held = await txn_of(ai, "cus_0007", status="on_hold")
    assert held["hold_reason"] is None
    as_human = (await human.get(f"/v1/transactions/{held['id']}")).json()
    assert "source-of-funds" in as_human["hold_reason"]
    r = await ai.post(f"/v1/transactions/{held['id']}/cancel")
    assert error_code(r) == "under_review"
    assert "compliance" in r.json()["error"]["message"]


async def test_verification_link_only_while_verification_is_open(ai: Client) -> None:
    assert (await ai.post("/v1/customers/cus_0009/verification-link")).status_code == 200
    r = await ai.post("/v1/customers/cus_0003/verification-link")
    assert error_code(r) == "verification_not_open"


# --- tickets and audit ------------------------------------------------------------------


async def test_ticket_lifecycle_and_audit_trail(ai: Client, human: Client) -> None:
    t = await ai.post("/v1/tickets", {"customer_id": "cus_0010", "subject": "Unknown BTC send"})
    assert t.status_code == 201, t.text
    tid = t.json()["id"]
    await ai.post(
        f"/v1/tickets/{tid}/messages",
        {"author_kind": "customer", "body": "I didn't send this BTC!"},
    )
    await ai.post(
        "/v1/customers/cus_0010/lock", {"reason": "Customer reports a send they didn't make"}
    )
    r = await ai.post(
        f"/v1/tickets/{tid}/escalate",
        {
            "queue": "security",
            "summary": "Customer reports a BTC send 2 hours ago they didn't make. Account locked.",
        },
    )
    ticket = r.json()
    assert ticket["status"] == "escalated"
    assert ticket["queue"] == "security"
    assert [m["author_kind"] for m in ticket["messages"]] == ["customer"]

    # An AI agent can't pose as a human agent.
    r = await ai.post(f"/v1/tickets/{tid}/messages", {"author_kind": "human_agent", "body": "hi"})
    assert error_code(r) == "wrong_author"

    # The audit log is for humans, and records who did what.
    assert (await ai.get("/v1/audit", customer_id="cus_0010")).status_code == 403
    audit = (await human.get("/v1/audit", customer_id="cus_0010")).json()
    actions = [(e["action"], e["actor_id"]) for e in reversed(audit)]
    assert actions == [
        ("create_ticket", "dev-ai-agent"),
        ("add_message", "dev-ai-agent"),
        ("lock_account", "dev-ai-agent"),
        ("escalate_ticket", "dev-ai-agent"),
    ]
    assert all("body" not in e["details"] for e in audit)  # no message text in the audit log


async def test_validation_errors_use_the_error_format(ai: Client) -> None:
    r = await ai.post("/v1/customers/cus_0010/lock", {"reason": "x", "extra": 1})
    assert r.status_code == 422
    assert error_code(r) == "invalid_request"
    assert "reason" in r.json()["error"]["message"]
