"""Database schema (SQLAlchemy 2, async). SQLite for development and tests;
the same models run on PostgreSQL."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Index,
    String,
    TypeDecorator,
    UniqueConstraint,
    event,
)
from sqlalchemy.engine import Dialect
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class UTCDateTime(TypeDecorator[datetime]):
    """Timezone-aware UTC datetimes on every database (SQLite drops the zone)."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("naive datetime")
        return value.astimezone(UTC).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        return None if value is None else value.replace(tzinfo=UTC)


class Base(DeclarativeBase):
    type_annotation_map = {datetime: UTCDateTime}  # noqa: RUF012 (SQLAlchemy API)


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    full_name: Mapped[str]
    email: Mapped[str] = mapped_column(unique=True)
    country: Mapped[str] = mapped_column(String(2))
    tier: Mapped[str]
    kyc_status: Mapped[str]
    account_status: Mapped[str]
    lock_reason: Mapped[str | None]
    two_factor_enabled: Mapped[bool]
    created_at: Mapped[datetime]


class Balance(Base):
    __tablename__ = "balances"

    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"), primary_key=True)
    currency: Mapped[str] = mapped_column(String(4), primary_key=True)
    available_minor: Mapped[int]
    held_minor: Mapped[int]


class Transaction(Base):
    __tablename__ = "transactions"
    __table_args__ = (Index("ix_transactions_customer_created", "customer_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"))
    type: Mapped[str]
    status: Mapped[str]
    amount_minor: Mapped[int]
    fee_minor: Mapped[int]
    currency: Mapped[str] = mapped_column(String(4))
    description: Mapped[str]
    failure_reason: Mapped[str | None]
    # Internal only: never shown to AI agents (see app.py).
    hold_reason: Mapped[str | None]
    fee_refunded: Mapped[bool] = mapped_column(default=False)
    disputed: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime]


class Dispute(Base):
    __tablename__ = "disputes"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    transaction_id: Mapped[str] = mapped_column(ForeignKey("transactions.id"), unique=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"))
    reason: Mapped[str]
    status: Mapped[str]
    created_at: Mapped[datetime]


class Ticket(Base):
    __tablename__ = "tickets"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"), index=True)
    subject: Mapped[str]
    channel: Mapped[str]
    status: Mapped[str]
    queue: Mapped[str | None]
    escalation_summary: Mapped[str | None]
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]


class TicketMessage(Base):
    __tablename__ = "ticket_messages"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("tickets.id"), index=True)
    author_kind: Mapped[str]
    author_id: Mapped[str]
    body: Mapped[str]
    created_at: Mapped[datetime]


class Approval(Base):
    __tablename__ = "approvals"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    action: Mapped[str]
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"))
    params: Mapped[dict[str, Any]] = mapped_column(JSON)
    reason: Mapped[str]
    status: Mapped[str]
    requested_by: Mapped[str]
    decided_by: Mapped[str | None]
    decision_note: Mapped[str | None]
    created_at: Mapped[datetime]
    decided_at: Mapped[datetime | None]


class AuditEntry(Base):
    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    at: Mapped[datetime]
    actor_id: Mapped[str]
    actor_kind: Mapped[str]
    action: Mapped[str]
    customer_id: Mapped[str | None] = mapped_column(index=True)
    target_id: Mapped[str | None]
    approval_id: Mapped[str | None]
    details: Mapped[dict[str, Any]] = mapped_column(JSON)


class IdempotencyRecord(Base):
    """Responses to writes, so a retried request (agents retry) is not applied twice."""

    __tablename__ = "idempotency"
    __table_args__ = (UniqueConstraint("actor_id", "key"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    actor_id: Mapped[str]
    key: Mapped[str] = mapped_column(String(128))
    request_hash: Mapped[str] = mapped_column(String(64))
    status_code: Mapped[int]
    response: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime]


def make_engine(url: str) -> AsyncEngine:
    if not url.startswith("sqlite"):
        return create_async_engine(url, pool_pre_ping=True)
    if url.rstrip("/").endswith(("sqlite+aiosqlite:", ":memory:")):
        # Each pooled connection would get its own empty database.
        raise ValueError("use a SQLite file, not an in-memory database")
    engine = create_async_engine(url, connect_args={"timeout": 15})

    # SQLite's default (deferred) transactions let two writers interleave and
    # then fail; BEGIN IMMEDIATE makes each transaction wait its turn, which is
    # the serialisation the API's conditional updates rely on. Recipe from the
    # SQLAlchemy pysqlite/aiosqlite documentation.
    @event.listens_for(engine.sync_engine, "connect")
    def _autocommit_driver(dbapi_conn: Any, _: Any) -> None:
        dbapi_conn.isolation_level = None

    @event.listens_for(engine.sync_engine, "begin")
    def _begin_immediate(conn: Any) -> None:
        conn.exec_driver_sql("BEGIN IMMEDIATE")

    return engine


def make_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


async def create_schema(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
