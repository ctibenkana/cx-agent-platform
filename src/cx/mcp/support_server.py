"""MCP server: Acme Wallet's support actions as tools for AI agents.

Design choices (see docs/mcp.md):

- Least privilege: the server authenticates to the support API as an AI
  agent and exposes no human-only action (unlocking accounts, two-factor
  resets, deciding approvals, the audit log). The backend would refuse them
  anyway; not offering them keeps the model from trying.
- Task-shaped tools, not one tool per endpoint: get_customer_overview
  returns profile, balances and recent activity in one call.
- Every result is typed (Pydantic -> outputSchema + structuredContent) and its
  text form is compact JSON without nulls, to keep tokens down.
- Refusals come back as tool errors with the backend's code and its advice
  on what to do instead, so the model can recover.
- Annotations (read-only, destructive, idempotent) let clients decide which
  calls need confirmation.
"""

from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, Field

from cx.backend.domain import Queue, TxnStatus, TxnType
from cx.mcp.backend_client import BackendClient, BackendError

INSTRUCTIONS = """\
Tools for Acme Wallet customer support (a fictional fintech). You act as an AI
support agent. Look facts up before acting; never guess ids, amounts or
dates. Some actions need a human: when a tool says approval_required, request
approval and tell the customer a colleague is reviewing it. Never tell a
customer why a withdrawal is under review. Escalate what only a human can do.
"""

CustomerId = Annotated[str, Field(pattern=r"^cus_\w+$", description="Customer id, e.g. cus_0001.")]
TxnId = Annotated[str, Field(pattern=r"^txn_\w+$", description="Transaction id, e.g. txn_000123.")]
TicketId = Annotated[str, Field(pattern=r"^tkt_\w+$", description="Ticket id.")]
Reason = Annotated[str, Field(min_length=3, max_length=2000)]

# Tool groups, so step 5's specialist agents can each get only the tools they need.
TOOLSETS: dict[str, list[str]] = {
    "lookup": [
        "find_customer",
        "get_customer_overview",
        "search_transactions",
        "get_transaction",
    ],
    "tickets": [
        "create_ticket",
        "get_ticket",
        "add_ticket_message",
        "escalate_ticket",
        "resolve_ticket",
    ],
    "payments": [
        "open_card_dispute",
        "cancel_withdrawal",
        "refund_fee",
        "request_fee_refund_approval",
        "request_goodwill_credit_approval",
        "issue_goodwill_credit",
        "get_approval",
    ],
    "account": ["lock_account", "send_verification_link"],
}


# --- views: what the model sees ----------------------------------------------------------


class Customer(BaseModel):
    id: str
    name: str
    email: str
    country: str
    tier: str
    kyc_status: str
    account_status: str
    lock_reason: str | None = None
    two_factor_enabled: bool
    customer_since: str


class Balance(BaseModel):
    currency: str
    available: str
    held: str


class Txn(BaseModel):
    id: str
    customer_id: str
    type: TxnType
    status: TxnStatus
    amount: str
    fee: str
    currency: str
    at: datetime
    description: str
    failure_reason: str | None = None
    fee_refunded: bool
    disputed: bool


class Customers(BaseModel):
    customers: list[Customer]


class Overview(BaseModel):
    customer: Customer
    balances: list[Balance]
    recent_transactions: list[Txn] = Field(description="Newest first.")
    has_more_transactions: bool


class TxnPage(BaseModel):
    transactions: list[Txn]
    has_more: bool


class Message(BaseModel):
    author: str
    body: str
    at: datetime


class Ticket(BaseModel):
    id: str
    customer_id: str
    subject: str
    status: str
    queue: str | None = None
    messages: list[Message]


class Dispute(BaseModel):
    dispute_id: str
    transaction_id: str
    status: str
    next_steps: str


class Credit(BaseModel):
    credit_transaction_id: str
    amount: str
    currency: str
    approval_id: str | None = None


class Approval(BaseModel):
    approval_id: str
    customer_id: str
    action: str
    status: Literal["pending", "approved", "rejected", "used"]
    params: dict[str, str]
    decision_note: str | None = Field(
        default=None, description="Internal reviewer note. Don't quote it to the customer."
    )


class Done(BaseModel):
    ok: bool
    detail: str


def customer_view(c: dict[str, Any]) -> Customer:
    return Customer(
        id=c["id"],
        name=c["full_name"],
        email=c["email"],
        country=c["country"],
        tier=c["tier"],
        kyc_status=c["kyc_status"],
        account_status=c["account_status"],
        lock_reason=c["lock_reason"],
        two_factor_enabled=c["two_factor_enabled"],
        customer_since=c["created_at"][:10],
    )


def txn_view(t: dict[str, Any]) -> Txn:
    return Txn(
        id=t["id"],
        customer_id=t["customer_id"],
        type=t["type"],
        status=t["status"],
        amount=t["amount"],
        fee=t["fee"],
        currency=t["currency"],
        at=t["created_at"],
        description=t["description"],
        failure_reason=t["failure_reason"],
        fee_refunded=t["fee_refunded"],
        disputed=t["disputed"],
    )


def ticket_view(t: dict[str, Any]) -> Ticket:
    authors = {"customer": "customer", "ai_agent": "agent", "human_agent": "human agent"}
    return Ticket(
        id=t["id"],
        customer_id=t["customer_id"],
        subject=t["subject"],
        status=t["status"],
        queue=t["queue"],
        messages=[
            Message(author=authors[m["author_kind"]], body=m["body"], at=m["created_at"])
            for m in t["messages"]
        ],
    )


def approval_view(a: dict[str, Any]) -> Approval:
    return Approval(
        approval_id=a["id"],
        customer_id=a["customer_id"],
        action=a["action"],
        status=a["status"],
        params=a["params"],
        decision_note=a["decision_note"],
    )


def compact[M: BaseModel](model: M) -> CallToolResult:
    """Structured content for programs; compact JSON text (no nulls, no
    indentation) for the model, which is roughly a third fewer tokens than
    the SDK's default rendering."""
    return CallToolResult(
        content=[TextContent(type="text", text=model.model_dump_json(exclude_none=True))],
        structured_content=model.model_dump(mode="json"),
    )


async def call[T](op: Awaitable[T]) -> T:
    try:
        return await op
    except BackendError as e:
        raise ToolError(str(e)) from None


READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)


def write(*, destructive: bool, idempotent: bool) -> ToolAnnotations:
    return ToolAnnotations(
        read_only_hint=False,
        destructive_hint=destructive,
        idempotent_hint=idempotent,
        open_world_hint=False,
    )


def create_support_server(backend: BackendClient) -> MCPServer[Any]:
    @asynccontextmanager
    async def lifespan(_: MCPServer[Any]) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await backend.aclose()

    mcp: MCPServer[Any] = MCPServer(
        "acme-support",
        title="Acme Wallet support tools",
        instructions=INSTRUCTIONS,
        version="0.2.0",
        lifespan=lifespan,
    )

    # --- lookup --------------------------------------------------------------------------

    @mcp.tool(annotations=READ)
    async def find_customer(email: str) -> Annotated[CallToolResult, Customers]:
        """Find a customer by email address (exact match, case-insensitive)."""
        found = await call(backend.get("/v1/customers", email=email))
        return compact(Customers(customers=[customer_view(c) for c in found]))

    @mcp.tool(annotations=READ)
    async def get_customer_overview(
        customer_id: CustomerId,
        recent: Annotated[int, Field(ge=1, le=50)] = 10,
    ) -> Annotated[CallToolResult, Overview]:
        """Start here: a customer's profile (verification and account status), balances
        and most recent transactions, in one call."""
        c = await call(backend.get(f"/v1/customers/{customer_id}"))
        balances = await call(backend.get(f"/v1/customers/{customer_id}/balances"))
        page = await call(backend.get(f"/v1/customers/{customer_id}/transactions", limit=recent))
        return compact(
            Overview(
                customer=customer_view(c),
                balances=[Balance(**b) for b in balances],
                recent_transactions=[txn_view(t) for t in page["items"]],
                has_more_transactions=page["has_more"],
            )
        )

    @mcp.tool(annotations=READ)
    async def search_transactions(
        customer_id: CustomerId,
        type: TxnType | None = None,
        status: TxnStatus | None = None,
        limit: Annotated[int, Field(ge=1, le=100)] = 20,
        offset: Annotated[int, Field(ge=0)] = 0,
    ) -> Annotated[CallToolResult, TxnPage]:
        """A customer's transactions, newest first, optionally filtered by type and status
        (e.g. status=failed to find a failed withdrawal)."""
        page = await call(
            backend.get(
                f"/v1/customers/{customer_id}/transactions",
                type=type,
                status=status,
                limit=limit,
                offset=offset,
            )
        )
        return compact(
            TxnPage(transactions=[txn_view(t) for t in page["items"]], has_more=page["has_more"])
        )

    @mcp.tool(annotations=READ)
    async def get_transaction(transaction_id: TxnId) -> Annotated[CallToolResult, Txn]:
        """One transaction by id."""
        return compact(txn_view(await call(backend.get(f"/v1/transactions/{transaction_id}"))))

    # --- tickets -------------------------------------------------------------------------

    @mcp.tool(annotations=write(destructive=False, idempotent=False))
    async def create_ticket(
        customer_id: CustomerId,
        subject: Annotated[str, Field(min_length=3, max_length=200)],
        channel: Literal["chat", "email"] = "chat",
    ) -> Annotated[CallToolResult, Ticket]:
        """Open a support ticket for a conversation. Create one per conversation, before
        escalating or recording messages."""
        body = {"customer_id": customer_id, "subject": subject, "channel": channel}
        return compact(ticket_view(await call(backend.post("/v1/tickets", body))))

    @mcp.tool(annotations=READ)
    async def get_ticket(ticket_id: TicketId) -> Annotated[CallToolResult, Ticket]:
        """A ticket with its messages."""
        return compact(ticket_view(await call(backend.get(f"/v1/tickets/{ticket_id}"))))

    @mcp.tool(annotations=write(destructive=False, idempotent=False))
    async def add_ticket_message(
        ticket_id: TicketId,
        author: Literal["customer", "agent"],
        body: Annotated[str, Field(min_length=1, max_length=8000)],
    ) -> Annotated[CallToolResult, Ticket]:
        """Record a message on the ticket: what the customer wrote, or your reply."""
        kind = "customer" if author == "customer" else "ai_agent"
        payload = {"author_kind": kind, "body": body}
        return compact(
            ticket_view(await call(backend.post(f"/v1/tickets/{ticket_id}/messages", payload)))
        )

    @mcp.tool(annotations=write(destructive=False, idempotent=True))
    async def escalate_ticket(
        ticket_id: TicketId,
        queue: Queue,
        summary: Annotated[
            str,
            Field(
                min_length=10,
                max_length=4000,
                description="Handover for the human team: what the customer wants, what you "
                "checked, what you told them. Facts only, no guesses.",
            ),
        ],
    ) -> Annotated[CallToolResult, Ticket]:
        """Hand the ticket to a human team. security: takeovers, scams, unlocking,
        two-factor resets. compliance: withdrawals under review, rejected verification.
        disputes: card disputes outside the window. privacy: data requests. general:
        anything else a human must do."""
        payload = {"queue": queue, "summary": summary}
        return compact(
            ticket_view(await call(backend.post(f"/v1/tickets/{ticket_id}/escalate", payload)))
        )

    @mcp.tool(annotations=write(destructive=False, idempotent=True))
    async def resolve_ticket(ticket_id: TicketId) -> Annotated[CallToolResult, Ticket]:
        """Mark the ticket resolved once the customer's request is fully handled."""
        return compact(ticket_view(await call(backend.post(f"/v1/tickets/{ticket_id}/resolve"))))

    # --- payments ------------------------------------------------------------------------

    @mcp.tool(annotations=write(destructive=False, idempotent=True))
    async def open_card_dispute(
        transaction_id: TxnId, reason: Reason
    ) -> Annotated[CallToolResult, Dispute]:
        """Dispute a completed card purchase (within 120 days). Not for crypto sends,
        which are irreversible."""
        d = await call(
            backend.post(f"/v1/transactions/{transaction_id}/dispute", {"reason": reason})
        )
        return compact(
            Dispute(
                dispute_id=d["id"],
                transaction_id=transaction_id,
                status=d["status"],
                next_steps="The disputes team reviews it with the card network, usually in "
                "30-45 days, and may ask for evidence. Don't promise an outcome.",
            )
        )

    @mcp.tool(annotations=write(destructive=True, idempotent=True))
    async def cancel_withdrawal(transaction_id: TxnId) -> Annotated[CallToolResult, Txn]:
        """Cancel a pending bank withdrawal; the amount and fee return to the balance.
        Only when the customer asks for it."""
        return compact(
            txn_view(await call(backend.post(f"/v1/transactions/{transaction_id}/cancel")))
        )

    @mcp.tool(annotations=write(destructive=True, idempotent=True))
    async def refund_fee(
        transaction_id: TxnId,
        approval_id: Annotated[
            str | None,
            Field(
                description="Omit for fees of 25.00 or less. Over 25.00: the approval_id "
                "that request_fee_refund_approval returned, once approved. Never make one up."
            ),
        ] = None,
    ) -> Annotated[CallToolResult, Credit]:
        """Refund the fee of a failed or reversed transaction. Fees up to 25.00 you can
        refund directly; larger ones need an approved request_fee_refund_approval."""
        body = {"approval_id": approval_id} if approval_id else {}
        r = await call(backend.post(f"/v1/transactions/{transaction_id}/fee-refund", body))
        t = r["transaction"]
        return compact(
            Credit(
                credit_transaction_id=t["id"],
                amount=t["amount"],
                currency=t["currency"],
                approval_id=r["approval_id"],
            )
        )

    @mcp.tool(annotations=write(destructive=False, idempotent=False))
    async def request_fee_refund_approval(
        customer_id: CustomerId, transaction_id: TxnId, reason: Reason
    ) -> Annotated[CallToolResult, Approval]:
        """Ask a human to approve refunding a fee over 25.00. Returns a pending approval;
        check it with get_approval, then call refund_fee with its approval_id."""
        body = {
            "action": "fee_refund",
            "customer_id": customer_id,
            "params": {"transaction_id": transaction_id},
            "reason": reason,
        }
        return compact(approval_view(await call(backend.post("/v1/approvals", body))))

    @mcp.tool(annotations=write(destructive=False, idempotent=False))
    async def request_goodwill_credit_approval(
        customer_id: CustomerId,
        amount: Annotated[str, Field(pattern=r"^\d+(\.\d{1,2})?$", description='e.g. "10.00"')],
        currency: Literal["EUR", "GBP", "USD"],
        reason: Reason,
    ) -> Annotated[CallToolResult, Approval]:
        """Ask a human to approve a goodwill credit (at most 50.00) for a poor experience
        caused by Acme Wallet. Never a substitute for a refund. Don't promise it to the
        customer before it is approved."""
        body = {
            "action": "goodwill_credit",
            "customer_id": customer_id,
            "params": {"amount": amount, "currency": currency},
            "reason": reason,
        }
        return compact(approval_view(await call(backend.post("/v1/approvals", body))))

    @mcp.tool(annotations=write(destructive=True, idempotent=True))
    async def issue_goodwill_credit(
        customer_id: CustomerId,
        amount: Annotated[str, Field(pattern=r"^\d+(\.\d{1,2})?$")],
        currency: Literal["EUR", "GBP", "USD"],
        reason: Reason,
        approval_id: str,
    ) -> Annotated[CallToolResult, Credit]:
        """Pay an approved goodwill credit, with exactly the approved amount and currency."""
        body = {
            "amount": amount,
            "currency": currency,
            "reason": reason,
            "approval_id": approval_id,
        }
        r = await call(backend.post(f"/v1/customers/{customer_id}/goodwill-credit", body))
        t = r["transaction"]
        return compact(
            Credit(
                credit_transaction_id=t["id"],
                amount=t["amount"],
                currency=t["currency"],
                approval_id=r["approval_id"],
            )
        )

    @mcp.tool(annotations=READ)
    async def get_approval(approval_id: str) -> Annotated[CallToolResult, Approval]:
        """Check whether a human has decided an approval request."""
        return compact(approval_view(await call(backend.get(f"/v1/approvals/{approval_id}"))))

    # --- account -------------------------------------------------------------------------

    @mcp.tool(annotations=write(destructive=True, idempotent=True))
    async def lock_account(
        customer_id: CustomerId, reason: Reason
    ) -> Annotated[CallToolResult, Customer]:
        """Lock the account at once: stops payments, withdrawals and sends. Do it whenever
        the customer reports activity they didn't make or a possible scam; no proof needed.
        Only a human can unlock, so escalate to security afterwards."""
        c = await call(backend.post(f"/v1/customers/{customer_id}/lock", {"reason": reason}))
        return compact(customer_view(c))

    @mcp.tool(annotations=write(destructive=False, idempotent=False))
    async def send_verification_link(customer_id: CustomerId) -> Annotated[CallToolResult, Done]:
        """Email a new identity-verification link (only while verification is unverified or
        pending)."""
        r = await call(backend.post(f"/v1/customers/{customer_id}/verification-link"))
        return compact(Done(ok=r["ok"], detail=r["detail"]))

    return mcp
