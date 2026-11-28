"""Request and response bodies. Field descriptions are written for the agents
that will read them (they become MCP tool documentation)."""

from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from cx.backend.domain import (
    AccountStatus,
    ApprovalAction,
    ApprovalStatus,
    AuthorKind,
    KycStatus,
    Queue,
    TicketStatus,
    Tier,
    TxnStatus,
    TxnType,
)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ErrorBody(BaseModel):
    code: str = Field(description="Stable machine-readable error code.")
    message: str = Field(description="What went wrong and what to do instead.")


class ErrorOut(BaseModel):
    error: ErrorBody


class CustomerOut(BaseModel):
    id: str
    full_name: str
    email: str
    country: str
    tier: Tier
    kyc_status: KycStatus = Field(description="Identity verification status.")
    account_status: AccountStatus
    lock_reason: str | None
    two_factor_enabled: bool
    created_at: datetime


class BalanceOut(BaseModel):
    currency: str
    available: str = Field(description="Spendable amount, as a decimal string.")
    held: str = Field(description="Amount reserved by pending transactions.")


class TransactionOut(BaseModel):
    id: str
    customer_id: str
    type: TxnType
    status: TxnStatus
    amount: str = Field(description="Decimal string in the transaction's currency.")
    fee: str
    currency: str
    description: str
    failure_reason: str | None
    hold_reason: str | None = Field(
        description="Internal reason for a compliance hold. Shown to human agents only."
    )
    fee_refunded: bool
    disputed: bool
    created_at: datetime


class TransactionPage(BaseModel):
    items: list[TransactionOut]
    has_more: bool


class DisputeIn(Strict):
    reason: str = Field(min_length=3, max_length=2000)


class DisputeOut(BaseModel):
    id: str
    transaction_id: str
    status: str
    created_at: datetime


class ApprovalRef(Strict):
    approval_id: str | None = Field(
        default=None, description="An approved approval request, when the action needs one."
    )


class GoodwillIn(Strict):
    amount: Decimal = Field(gt=0)
    currency: str
    reason: str = Field(min_length=3, max_length=2000)
    approval_id: str | None = None


class CreditOut(BaseModel):
    transaction: TransactionOut
    approval_id: str | None


class LockIn(Strict):
    reason: str = Field(min_length=3, max_length=500)


class NoteIn(Strict):
    note: str = Field(min_length=3, max_length=500)


class ActionOut(BaseModel):
    ok: bool
    detail: str


class TicketIn(Strict):
    customer_id: str
    subject: str = Field(min_length=3, max_length=200)
    channel: str = Field(default="chat", pattern="^(chat|email)$")


class MessageIn(Strict):
    author_kind: AuthorKind
    body: str = Field(min_length=1, max_length=8000)


class MessageOut(BaseModel):
    author_kind: AuthorKind
    author_id: str
    body: str
    created_at: datetime


class EscalateIn(Strict):
    queue: Queue
    summary: str = Field(
        min_length=10,
        max_length=4000,
        description="Handover note for the human team: the problem, what was checked, "
        "what the customer was told.",
    )


class TicketOut(BaseModel):
    id: str
    customer_id: str
    subject: str
    channel: str
    status: TicketStatus
    queue: Queue | None
    escalation_summary: str | None
    created_at: datetime
    updated_at: datetime
    messages: list[MessageOut]


class ApprovalIn(Strict):
    action: ApprovalAction
    customer_id: str
    params: dict[str, Any] = Field(
        description='fee_refund: {"transaction_id": ...}; '
        'goodwill_credit: {"amount": "10.00", "currency": "USD"}.'
    )
    reason: str = Field(min_length=10, max_length=2000)


class DecisionIn(Strict):
    approve: bool
    note: str = Field(min_length=3, max_length=2000)


class ApprovalOut(BaseModel):
    id: str
    action: ApprovalAction
    customer_id: str
    params: dict[str, Any]
    reason: str
    status: ApprovalStatus
    requested_by: str
    decided_by: str | None
    decision_note: str | None
    created_at: datetime
    decided_at: datetime | None


class AuditOut(BaseModel):
    at: datetime
    actor_id: str
    actor_kind: str
    action: str
    customer_id: str | None
    target_id: str | None
    approval_id: str | None
    details: dict[str, Any]
