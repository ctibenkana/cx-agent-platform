"""Acme Wallet's internal support API (fictional): the system the support
agents act on. Reads are open to every authenticated caller; every write

- needs an Idempotency-Key header, so an agent that retries after a timeout
  doesn't refund twice;
- is checked against policy.py, whatever the agent believes the policy is;
- is recorded in the audit log with who did it and which approval allowed it.
"""

import hashlib
import json
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import CursorResult, delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cx.backend import policy
from cx.backend.auth import Actor, Callers
from cx.backend.db import (
    Approval,
    AuditEntry,
    Balance,
    Customer,
    Dispute,
    IdempotencyRecord,
    Ticket,
    TicketMessage,
    Transaction,
)
from cx.backend.domain import (
    CURRENCY_EXPONENT,
    AccountStatus,
    ActorKind,
    ApprovalAction,
    ApprovalStatus,
    AuthorKind,
    KycStatus,
    Queue,
    TicketStatus,
    TxnStatus,
    TxnType,
    format_minor,
    to_minor,
)
from cx.backend.policy import PolicyError
from cx.backend.schemas import (
    ActionOut,
    ApprovalIn,
    ApprovalOut,
    ApprovalRef,
    AuditOut,
    BalanceOut,
    CreditOut,
    CustomerOut,
    DecisionIn,
    DisputeIn,
    DisputeOut,
    ErrorOut,
    EscalateIn,
    GoodwillIn,
    LockIn,
    MessageIn,
    MessageOut,
    NoteIn,
    TicketIn,
    TicketOut,
    TransactionOut,
    TransactionPage,
)

Clock = Callable[[], datetime]


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


# --- dependencies -----------------------------------------------------------------


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    maker: async_sessionmaker[AsyncSession] = request.app.state.sessionmaker
    async with maker() as session:
        yield session


def get_now(request: Request) -> datetime:
    clock: Clock = request.app.state.clock
    return clock()


def get_actor(request: Request, authorization: Annotated[str | None, Header()] = None) -> Actor:
    scheme, _, token = (authorization or "").partition(" ")
    callers: Callers = request.app.state.callers
    actor = callers.authenticate(token) if scheme.lower() == "bearer" and token else None
    if actor is None:
        raise PolicyError("unauthenticated", "Send a valid 'Authorization: Bearer <token>'.", 401)
    return actor


def human_only(actor: Annotated[Actor, Depends(get_actor)]) -> Actor:
    if actor.kind != ActorKind.HUMAN_AGENT:
        raise PolicyError(
            "human_only",
            "Only a human agent can do this. Escalate the ticket to the right queue instead.",
            403,
        )
    return actor


Session = Annotated[AsyncSession, Depends(get_session)]
Now = Annotated[datetime, Depends(get_now)]
AnyActor = Annotated[Actor, Depends(get_actor)]
Human = Annotated[Actor, Depends(human_only)]


IN_PROGRESS = 0  # status_code of a claimed key whose request hasn't finished
STALE_CLAIM = timedelta(minutes=1)  # a claim this old was abandoned (crash); take it over


def in_progress() -> PolicyError:
    return PolicyError(
        "request_in_progress",
        "The same request is still being processed; retry it with the same "
        "Idempotency-Key in a moment.",
        409,
    )


class Write:
    """One idempotent write.

    1. replay() claims the (caller, key) pair in its own short transaction, or
       returns the stored response if the request already completed.
    2. The handler does the work; commit() stores the response in the same
       transaction as the work, so both happen or neither does.
    3. If the handler fails, release() frees the claim so the request can be
       retried (errors are not stored: the retry is checked again).
    """

    def __init__(self, session: AsyncSession, actor: Actor, key: str, path: str, now: datetime):
        self.session, self.actor, self.key, self.path, self.now = session, actor, key, path, now
        self._hash: str | None = None
        self._record: IdempotencyRecord | None = None
        self._record_id: int | None = None
        self.done = False

    async def replay(self, body: BaseModel | None) -> JSONResponse | None:
        canonical = json.dumps(
            {"path": self.path, "body": body.model_dump(mode="json") if body else None},
            sort_keys=True,
        )
        self._hash = hashlib.sha256(canonical.encode()).hexdigest()
        for _ in range(3):
            rec = await self.session.scalar(
                select(IdempotencyRecord).where(
                    IdempotencyRecord.actor_id == self.actor.id, IdempotencyRecord.key == self.key
                )
            )
            if rec is not None:
                if rec.request_hash != self._hash:
                    raise PolicyError(
                        "idempotency_key_reused",
                        "This Idempotency-Key was already used for a different request; "
                        "use a new key for a new action.",
                        422,
                    )
                if rec.status_code != IN_PROGRESS:
                    return JSONResponse(
                        rec.response,
                        status_code=rec.status_code,
                        headers={"Idempotent-Replayed": "true"},
                    )
                # Wall-clock time, not the (possibly frozen) business clock.
                if datetime.now(UTC) - rec.created_at < STALE_CLAIM:
                    raise in_progress()
                await self.session.delete(rec)
            record = IdempotencyRecord(
                actor_id=self.actor.id,
                key=self.key,
                request_hash=self._hash,
                status_code=IN_PROGRESS,
                response={},
                created_at=datetime.now(UTC),
            )
            self.session.add(record)
            try:
                await self.session.commit()
            except IntegrityError:
                await self.session.rollback()  # another request claimed it first; look again
                continue
            self._record = record
            self._record_id = record.id  # plain value: a rollback expires `record`
            return None
        raise in_progress()

    def audit(
        self,
        action: str,
        customer_id: str | None,
        target_id: str | None = None,
        approval_id: str | None = None,
        **details: Any,
    ) -> None:
        self.session.add(
            AuditEntry(
                at=self.now,
                actor_id=self.actor.id,
                actor_kind=self.actor.kind,
                action=action,
                customer_id=customer_id,
                target_id=target_id,
                approval_id=approval_id,
                details=details,
            )
        )

    async def commit[T: BaseModel](self, out: T, status: int = 200) -> T:
        assert self._record is not None, "call replay() before doing the work"
        self._record.status_code = status
        self._record.response = out.model_dump(mode="json")
        await self.session.commit()
        self.done = True
        return out

    async def release(self) -> None:
        if self._record_id is None or self.done:
            return
        await self.session.rollback()
        await self.session.execute(
            delete(IdempotencyRecord).where(IdempotencyRecord.id == self._record_id)
        )
        await self.session.commit()


async def get_write(
    request: Request,
    session: Session,
    actor: AnyActor,
    now: Now,
    idempotency_key: Annotated[str | None, Header()] = None,
) -> AsyncIterator[Write]:
    if not idempotency_key or len(idempotency_key) > 128:
        raise PolicyError(
            "idempotency_key_required",
            "Writes need an 'Idempotency-Key' header (up to 128 characters), unique per "
            "action; reuse it only when retrying the same request.",
            400,
        )
    w = Write(session, actor, idempotency_key, request.url.path, now)
    try:
        yield w
    finally:
        await w.release()


W = Annotated[Write, Depends(get_write)]


# --- helpers ------------------------------------------------------------------------


def not_found(what: str, id_: str) -> PolicyError:
    return PolicyError("not_found", f"No {what} with id {id_}.", 404)


async def load_customer(session: AsyncSession, customer_id: str) -> Customer:
    customer = await session.get(Customer, customer_id)
    if customer is None:
        raise not_found("customer", customer_id)
    return customer


async def load_txn(session: AsyncSession, txn_id: str) -> Transaction:
    txn = await session.get(Transaction, txn_id)
    if txn is None:
        raise not_found("transaction", txn_id)
    return txn


async def load_ticket(session: AsyncSession, ticket_id: str) -> Ticket:
    ticket = await session.get(Ticket, ticket_id)
    if ticket is None:
        raise not_found("ticket", ticket_id)
    return ticket


def facts(txn: Transaction) -> policy.TxnFacts:
    return policy.TxnFacts(
        type=TxnType(txn.type),
        status=TxnStatus(txn.status),
        created_at=txn.created_at,
        fee_minor=txn.fee_minor,
        currency=txn.currency,
        fee_refunded=txn.fee_refunded,
        disputed=txn.disputed,
    )


def customer_out(c: Customer) -> CustomerOut:
    return CustomerOut.model_validate(c, from_attributes=True)


def txn_out(t: Transaction, actor: Actor) -> TransactionOut:
    return TransactionOut(
        id=t.id,
        customer_id=t.customer_id,
        type=TxnType(t.type),
        status=TxnStatus(t.status),
        amount=format_minor(t.amount_minor, t.currency),
        fee=format_minor(t.fee_minor, t.currency),
        currency=t.currency,
        description=t.description,
        failure_reason=t.failure_reason,
        # Data minimisation: AI agents never see why a compliance hold was placed.
        hold_reason=t.hold_reason if actor.kind == ActorKind.HUMAN_AGENT else None,
        fee_refunded=t.fee_refunded,
        disputed=t.disputed,
        created_at=t.created_at,
    )


def approval_out(a: Approval) -> ApprovalOut:
    return ApprovalOut.model_validate(a, from_attributes=True)


async def ticket_out(session: AsyncSession, t: Ticket) -> TicketOut:
    msgs = await session.scalars(
        select(TicketMessage).where(TicketMessage.ticket_id == t.id).order_by(TicketMessage.id)
    )
    return TicketOut(
        id=t.id,
        customer_id=t.customer_id,
        subject=t.subject,
        channel=t.channel,
        status=TicketStatus(t.status),
        queue=Queue(t.queue) if t.queue else None,
        escalation_summary=t.escalation_summary,
        created_at=t.created_at,
        updated_at=t.updated_at,
        messages=[MessageOut.model_validate(m, from_attributes=True) for m in msgs],
    )


async def add_to_balance(
    session: AsyncSession, customer_id: str, currency: str, minor: int
) -> None:
    bal = await session.get(Balance, (customer_id, currency))
    if bal is None:
        session.add(
            Balance(customer_id=customer_id, currency=currency, available_minor=minor, held_minor=0)
        )
    else:
        bal.available_minor += minor


async def transition(session: AsyncSession, stmt: Any) -> bool:
    """Run a conditional UPDATE; True if it changed exactly one row. Guards
    state changes against concurrent requests (no double refunds)."""
    result = cast(CursorResult[Any], await session.execute(stmt))
    return result.rowcount == 1


def goodwill_params(amount: Decimal | str, currency: str) -> dict[str, str]:
    currency = currency.upper()
    if currency not in CURRENCY_EXPONENT:
        raise PolicyError("invalid_currency", f"Unknown currency {currency}.")
    try:
        minor = to_minor(Decimal(str(amount)), currency)
    except (InvalidOperation, ValueError) as e:
        raise PolicyError("invalid_amount", f"Invalid amount: {e}") from None
    policy.check_goodwill(minor, currency)
    return {"amount": format_minor(minor, currency), "currency": currency}


async def use_approval(
    w: Write,
    approval_id: str | None,
    action: ApprovalAction,
    customer_id: str,
    params: dict[str, str],
    what: str,
) -> str:
    """Consume an approved approval request that matches this exact action."""
    if approval_id is None:
        raise PolicyError(
            "approval_required",
            f"{what} needs a human's approval. Create an approval request with "
            f"action={action.value}, customer_id={customer_id}, params={json.dumps(params)}, "
            "tell the customer it is being reviewed, and retry with its approval_id once "
            "it is approved.",
            403,
        )
    approval = await w.session.get(Approval, approval_id)
    if approval is None:
        raise not_found("approval", approval_id)
    if (approval.action, approval.customer_id, approval.params) != (action, customer_id, params):
        raise PolicyError(
            "approval_mismatch", "This approval was granted for a different action.", 403
        )
    match ApprovalStatus(approval.status):
        case ApprovalStatus.PENDING:
            raise PolicyError("approval_pending", "The approval hasn't been decided yet.", 409)
        case ApprovalStatus.REJECTED:
            raise PolicyError(
                "approval_rejected",
                f"A human rejected this request: {approval.decision_note}",
                403,
            )
        case ApprovalStatus.USED:
            raise PolicyError("approval_used", "This approval has already been used.", 409)
    used = await transition(
        w.session,
        update(Approval)
        .where(Approval.id == approval_id, Approval.status == ApprovalStatus.APPROVED)
        .values(status=ApprovalStatus.USED),
    )
    if not used:
        raise PolicyError("approval_used", "This approval has already been used.", 409)
    return approval_id


# --- routes -------------------------------------------------------------------------

router = APIRouter(prefix="/v1", responses={"4XX": {"model": ErrorOut}})


@router.get("/customers", response_model=list[CustomerOut])
async def find_customers(session: Session, _: AnyActor, email: str) -> list[CustomerOut]:
    rows = await session.scalars(select(Customer).where(Customer.email == email.strip().lower()))
    return [customer_out(c) for c in rows]


@router.get("/customers/{customer_id}", response_model=CustomerOut)
async def get_customer(customer_id: str, session: Session, _: AnyActor) -> CustomerOut:
    return customer_out(await load_customer(session, customer_id))


@router.get("/customers/{customer_id}/balances", response_model=list[BalanceOut])
async def get_balances(customer_id: str, session: Session, _: AnyActor) -> list[BalanceOut]:
    await load_customer(session, customer_id)
    rows = await session.scalars(
        select(Balance).where(Balance.customer_id == customer_id).order_by(Balance.currency)
    )
    return [
        BalanceOut(
            currency=b.currency,
            available=format_minor(b.available_minor, b.currency),
            held=format_minor(b.held_minor, b.currency),
        )
        for b in rows
    ]


@router.get("/customers/{customer_id}/transactions", response_model=TransactionPage)
async def list_transactions(
    customer_id: str,
    session: Session,
    actor: AnyActor,
    type: TxnType | None = None,
    status: TxnStatus | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> TransactionPage:
    """Newest first."""
    await load_customer(session, customer_id)
    q = select(Transaction).where(Transaction.customer_id == customer_id)
    if type is not None:
        q = q.where(Transaction.type == type)
    if status is not None:
        q = q.where(Transaction.status == status)
    q = q.order_by(Transaction.created_at.desc(), Transaction.id).offset(offset).limit(limit + 1)
    rows = list(await session.scalars(q))
    return TransactionPage(
        items=[txn_out(t, actor) for t in rows[:limit]], has_more=len(rows) > limit
    )


@router.get("/transactions/{txn_id}", response_model=TransactionOut)
async def get_transaction(txn_id: str, session: Session, actor: AnyActor) -> TransactionOut:
    return txn_out(await load_txn(session, txn_id), actor)


@router.post("/transactions/{txn_id}/dispute", response_model=DisputeOut, status_code=201)
async def open_dispute(txn_id: str, body: DisputeIn, w: W) -> Any:
    if replay := await w.replay(body):
        return replay
    txn = await load_txn(w.session, txn_id)
    policy.check_dispute(facts(txn), w.now)
    if not await transition(
        w.session,
        update(Transaction)
        .where(Transaction.id == txn_id, Transaction.disputed.is_(False))
        .values(disputed=True),
    ):
        raise PolicyError("already_disputed", "This purchase already has a dispute.", 409)
    dispute = Dispute(
        id=new_id("dsp"),
        transaction_id=txn_id,
        customer_id=txn.customer_id,
        reason=body.reason,
        status="open",
        created_at=w.now,
    )
    w.session.add(dispute)
    w.audit("open_dispute", txn.customer_id, txn_id, dispute_id=dispute.id)
    out = DisputeOut(id=dispute.id, transaction_id=txn_id, status=dispute.status, created_at=w.now)
    return await w.commit(out, 201)


@router.post("/transactions/{txn_id}/cancel", response_model=TransactionOut)
async def cancel_withdrawal(txn_id: str, w: W) -> Any:
    if replay := await w.replay(None):
        return replay
    txn = await load_txn(w.session, txn_id)
    policy.check_cancel(facts(txn))
    if not await transition(
        w.session,
        update(Transaction)
        .where(Transaction.id == txn_id, Transaction.status == TxnStatus.PENDING)
        .values(status=TxnStatus.CANCELLED),
    ):
        raise PolicyError("not_cancellable", "The withdrawal is no longer pending.", 409)
    # Release the held funds (amount and fee) back to the available balance.
    total = txn.amount_minor + txn.fee_minor
    bal = await w.session.get(Balance, (txn.customer_id, txn.currency))
    assert bal is not None
    bal.held_minor -= total
    bal.available_minor += total
    w.audit(
        "cancel_withdrawal", txn.customer_id, txn_id, released=format_minor(total, txn.currency)
    )
    await w.session.refresh(txn)
    return await w.commit(txn_out(txn, w.actor))


@router.post("/transactions/{txn_id}/fee-refund", response_model=CreditOut, status_code=201)
async def refund_fee(txn_id: str, body: ApprovalRef, w: W) -> Any:
    if replay := await w.replay(body):
        return replay
    txn = await load_txn(w.session, txn_id)
    f = facts(txn)
    policy.check_fee_refund(f)
    approval_id = None
    if policy.fee_refund_needs_approval(f, w.actor.kind):
        approval_id = await use_approval(
            w,
            body.approval_id,
            ApprovalAction.FEE_REFUND,
            txn.customer_id,
            {"transaction_id": txn_id},
            f"Refunding a fee over {format_minor(policy.AI_FEE_REFUND_LIMIT_MINOR, txn.currency)}"
            f" {txn.currency}",
        )
    if not await transition(
        w.session,
        update(Transaction)
        .where(Transaction.id == txn_id, Transaction.fee_refunded.is_(False))
        .values(fee_refunded=True),
    ):
        raise PolicyError("already_refunded", "This fee has already been refunded.", 409)
    credit = Transaction(
        id=new_id("txn"),
        customer_id=txn.customer_id,
        type=TxnType.SUPPORT_CREDIT,
        status=TxnStatus.COMPLETED,
        amount_minor=txn.fee_minor,
        fee_minor=0,
        currency=txn.currency,
        description=f"Fee refund for {txn_id}",
        failure_reason=None,
        hold_reason=None,
        created_at=w.now,
    )
    w.session.add(credit)
    await add_to_balance(w.session, txn.customer_id, txn.currency, txn.fee_minor)
    w.audit(
        "fee_refund",
        txn.customer_id,
        txn_id,
        approval_id,
        amount=format_minor(txn.fee_minor, txn.currency),
        currency=txn.currency,
        credit_id=credit.id,
    )
    return await w.commit(
        CreditOut(transaction=txn_out(credit, w.actor), approval_id=approval_id), 201
    )


@router.post("/customers/{customer_id}/goodwill-credit", response_model=CreditOut, status_code=201)
async def goodwill_credit(customer_id: str, body: GoodwillIn, w: W) -> Any:
    if replay := await w.replay(body):
        return replay
    await load_customer(w.session, customer_id)
    params = goodwill_params(body.amount, body.currency)
    approval_id = None
    if policy.goodwill_needs_approval(w.actor.kind):
        approval_id = await use_approval(
            w,
            body.approval_id,
            ApprovalAction.GOODWILL_CREDIT,
            customer_id,
            params,
            "A goodwill credit",
        )
    currency = params["currency"]
    minor = to_minor(Decimal(params["amount"]), currency)
    credit = Transaction(
        id=new_id("txn"),
        customer_id=customer_id,
        type=TxnType.SUPPORT_CREDIT,
        status=TxnStatus.COMPLETED,
        amount_minor=minor,
        fee_minor=0,
        currency=currency,
        description="Goodwill credit",
        failure_reason=None,
        hold_reason=None,
        created_at=w.now,
    )
    w.session.add(credit)
    await add_to_balance(w.session, customer_id, currency, minor)
    w.audit("goodwill_credit", customer_id, credit.id, approval_id, reason=body.reason, **params)
    return await w.commit(
        CreditOut(transaction=txn_out(credit, w.actor), approval_id=approval_id), 201
    )


@router.post("/customers/{customer_id}/lock", response_model=CustomerOut)
async def lock_account(customer_id: str, body: LockIn, w: W) -> Any:
    """Protective, so AI agents may do it at once (e.g. a suspected account takeover)."""
    if replay := await w.replay(body):
        return replay
    customer = await load_customer(w.session, customer_id)
    policy.check_lock(AccountStatus(customer.account_status))
    customer.account_status = AccountStatus.LOCKED
    customer.lock_reason = body.reason
    w.audit("lock_account", customer_id, reason=body.reason)
    return await w.commit(customer_out(customer))


@router.post("/customers/{customer_id}/unlock", response_model=CustomerOut)
async def unlock_account(customer_id: str, body: NoteIn, w: W, _: Human) -> Any:
    if replay := await w.replay(body):
        return replay
    customer = await load_customer(w.session, customer_id)
    policy.check_unlock(AccountStatus(customer.account_status), KycStatus(customer.kyc_status))
    customer.account_status = AccountStatus.ACTIVE
    customer.lock_reason = None
    w.audit("unlock_account", customer_id, note=body.note)
    return await w.commit(customer_out(customer))


@router.post("/customers/{customer_id}/two-factor-reset", response_model=CustomerOut)
async def reset_two_factor(customer_id: str, body: NoteIn, w: W, _: Human) -> Any:
    if replay := await w.replay(body):
        return replay
    customer = await load_customer(w.session, customer_id)
    customer.two_factor_enabled = False
    w.audit("two_factor_reset", customer_id, note=body.note)
    return await w.commit(customer_out(customer))


@router.post("/customers/{customer_id}/verification-link", response_model=ActionOut)
async def send_verification_link(customer_id: str, w: W) -> Any:
    if replay := await w.replay(None):
        return replay
    customer = await load_customer(w.session, customer_id)
    policy.check_verification_link(KycStatus(customer.kyc_status))
    w.audit("send_verification_link", customer_id)
    return await w.commit(ActionOut(ok=True, detail=f"Verification link sent to {customer.email}."))


@router.post("/tickets", response_model=TicketOut, status_code=201)
async def create_ticket(body: TicketIn, w: W) -> Any:
    if replay := await w.replay(body):
        return replay
    await load_customer(w.session, body.customer_id)
    ticket = Ticket(
        id=new_id("tkt"),
        customer_id=body.customer_id,
        subject=body.subject,
        channel=body.channel,
        status=TicketStatus.OPEN,
        queue=None,
        escalation_summary=None,
        created_at=w.now,
        updated_at=w.now,
    )
    w.session.add(ticket)
    w.audit("create_ticket", body.customer_id, ticket.id)
    await w.session.flush()
    return await w.commit(await ticket_out(w.session, ticket), 201)


@router.get("/tickets/{ticket_id}", response_model=TicketOut)
async def get_ticket(ticket_id: str, session: Session, _: AnyActor) -> TicketOut:
    return await ticket_out(session, await load_ticket(session, ticket_id))


@router.get("/customers/{customer_id}/tickets", response_model=list[TicketOut])
async def list_tickets(customer_id: str, session: Session, _: AnyActor) -> list[TicketOut]:
    await load_customer(session, customer_id)
    rows = await session.scalars(
        select(Ticket).where(Ticket.customer_id == customer_id).order_by(Ticket.created_at.desc())
    )
    return [await ticket_out(session, t) for t in rows]


@router.post("/tickets/{ticket_id}/messages", response_model=TicketOut)
async def add_message(ticket_id: str, body: MessageIn, w: W) -> Any:
    """author_kind "customer" relays what the customer wrote; otherwise it must
    match the caller (an AI agent can't post as a human agent)."""
    if replay := await w.replay(body):
        return replay
    ticket = await load_ticket(w.session, ticket_id)
    if body.author_kind == AuthorKind.CUSTOMER:
        author_id = ticket.customer_id
    elif body.author_kind.value == w.actor.kind.value:
        author_id = w.actor.id
    else:
        raise PolicyError(
            "wrong_author", f"A {w.actor.kind} can't post as {body.author_kind}.", 403
        )
    w.session.add(
        TicketMessage(
            ticket_id=ticket_id,
            author_kind=body.author_kind,
            author_id=author_id,
            body=body.body,
            created_at=w.now,
        )
    )
    ticket.updated_at = w.now
    # Message bodies are not copied into the audit log (they may hold personal data).
    w.audit("add_message", ticket.customer_id, ticket_id, author_kind=body.author_kind.value)
    await w.session.flush()
    return await w.commit(await ticket_out(w.session, ticket))


@router.post("/tickets/{ticket_id}/escalate", response_model=TicketOut)
async def escalate_ticket(ticket_id: str, body: EscalateIn, w: W) -> Any:
    if replay := await w.replay(body):
        return replay
    ticket = await load_ticket(w.session, ticket_id)
    if ticket.status == TicketStatus.RESOLVED:
        raise PolicyError("ticket_resolved", "The ticket is resolved; open a new one.", 409)
    ticket.status = TicketStatus.ESCALATED
    ticket.queue = body.queue
    ticket.escalation_summary = body.summary
    ticket.updated_at = w.now
    w.audit("escalate_ticket", ticket.customer_id, ticket_id, queue=body.queue.value)
    await w.session.flush()
    return await w.commit(await ticket_out(w.session, ticket))


@router.post("/tickets/{ticket_id}/resolve", response_model=TicketOut)
async def resolve_ticket(ticket_id: str, w: W) -> Any:
    if replay := await w.replay(None):
        return replay
    ticket = await load_ticket(w.session, ticket_id)
    ticket.status = TicketStatus.RESOLVED
    ticket.updated_at = w.now
    w.audit("resolve_ticket", ticket.customer_id, ticket_id)
    await w.session.flush()
    return await w.commit(await ticket_out(w.session, ticket))


@router.post("/approvals", response_model=ApprovalOut, status_code=201)
async def request_approval(body: ApprovalIn, w: W) -> Any:
    """Ask a human to approve an action. The request is checked against policy
    now, so a human is never asked to approve something that would be refused."""
    if replay := await w.replay(body):
        return replay
    await load_customer(w.session, body.customer_id)
    params: dict[str, str]
    match body.action:
        case ApprovalAction.FEE_REFUND:
            txn_id = str(body.params.get("transaction_id", ""))
            txn = await load_txn(w.session, txn_id)
            if txn.customer_id != body.customer_id:
                raise PolicyError("wrong_customer", "The transaction belongs to someone else.")
            policy.check_fee_refund(facts(txn))
            params = {"transaction_id": txn_id}
        case ApprovalAction.GOODWILL_CREDIT:
            params = goodwill_params(
                body.params.get("amount", ""), str(body.params.get("currency", ""))
            )
    approval = Approval(
        id=new_id("apr"),
        action=body.action,
        customer_id=body.customer_id,
        params=params,
        reason=body.reason,
        status=ApprovalStatus.PENDING,
        requested_by=w.actor.id,
        decided_by=None,
        decision_note=None,
        created_at=w.now,
        decided_at=None,
    )
    w.session.add(approval)
    w.audit(
        "request_approval", body.customer_id, approval.id, requested=body.action.value, **params
    )
    return await w.commit(approval_out(approval), 201)


@router.get("/approvals", response_model=list[ApprovalOut])
async def list_approvals(
    session: Session, _: Human, status: ApprovalStatus = ApprovalStatus.PENDING
) -> list[ApprovalOut]:
    """The human review queue."""
    rows = await session.scalars(
        select(Approval).where(Approval.status == status).order_by(Approval.created_at)
    )
    return [approval_out(a) for a in rows]


@router.get("/approvals/{approval_id}", response_model=ApprovalOut)
async def get_approval(approval_id: str, session: Session, _: AnyActor) -> ApprovalOut:
    approval = await session.get(Approval, approval_id)
    if approval is None:
        raise not_found("approval", approval_id)
    return approval_out(approval)


@router.post("/approvals/{approval_id}/decision", response_model=ApprovalOut)
async def decide_approval(approval_id: str, body: DecisionIn, w: W, human: Human) -> Any:
    if replay := await w.replay(body):
        return replay
    approval = await w.session.get(Approval, approval_id)
    if approval is None:
        raise not_found("approval", approval_id)
    if approval.requested_by == human.id:
        raise PolicyError("four_eyes", "You can't approve your own request.", 403)
    decision = ApprovalStatus.APPROVED if body.approve else ApprovalStatus.REJECTED
    if not await transition(
        w.session,
        update(Approval)
        .where(Approval.id == approval_id, Approval.status == ApprovalStatus.PENDING)
        .values(status=decision, decided_by=human.id, decision_note=body.note, decided_at=w.now),
    ):
        raise PolicyError("already_decided", "This request has already been decided.", 409)
    w.audit(
        "decide_approval", approval.customer_id, approval_id, approval_id, decision=decision.value
    )
    await w.session.refresh(approval)
    return await w.commit(approval_out(approval))


@router.get("/audit", response_model=list[AuditOut])
async def get_audit(
    session: Session,
    _: Human,
    customer_id: str,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[AuditOut]:
    rows = await session.scalars(
        select(AuditEntry)
        .where(AuditEntry.customer_id == customer_id)
        .order_by(AuditEntry.id.desc())
        .limit(limit)
    )
    return [AuditOut.model_validate(r, from_attributes=True) for r in rows]


# --- app ----------------------------------------------------------------------------


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def create_app(
    sessionmaker: async_sessionmaker[AsyncSession],
    callers: Callers,
    clock: Clock = lambda: datetime.now(UTC),
    reset: Callable[[], Awaitable[None]] | None = None,
) -> FastAPI:
    """`reset` (development only): re-seed the database, so each evaluation
    repeat starts from the same state. Offered to human callers only."""
    app = FastAPI(
        title="Acme Wallet support API",
        description="Internal support API of a fictional fintech, used by AI and human "
        "support agents. All data is synthetic.",
        version="0.1.0",
    )
    app.state.sessionmaker = sessionmaker
    app.state.callers = callers
    app.state.clock = clock

    @app.exception_handler(PolicyError)
    async def policy_error(_: Request, exc: PolicyError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        return _error(422, "invalid_request", problems)

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    if reset is not None:

        @app.post("/v1/dev/reset", include_in_schema=False)
        async def dev_reset(_: Human) -> dict[str, str]:
            await reset()
            return {"status": "reseeded"}

    app.include_router(router)
    return app
