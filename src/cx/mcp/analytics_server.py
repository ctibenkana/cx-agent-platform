"""MCP server: read-only SQL over the support database, for questions like
"how many withdrawals failed this week, and why?".

Letting a model write SQL is only safe with hard limits that don't depend on
the model behaving:

- the database is opened read-only (SQLite mode=ro, PRAGMA query_only);
- an SQLite authorizer allows SELECT and nothing else (no PRAGMA, ATTACH,
  writes, or file functions) and only reads of allowlisted columns: names,
  emails, free text (message bodies, reasons, notes) and compliance hold
  reasons can't be read even inside an expression;
- one statement per call, a row cap, and a time limit.
"""

import argparse
import asyncio
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, ToolAnnotations
from pydantic import BaseModel, Field

from cx.mcp.support_server import compact

# table -> {column: description}. Anything not listed is unreadable.
ALLOWED: dict[str, dict[str, str]] = {
    "customers": {
        "id": "customer id",
        "country": "ISO country code",
        "tier": "standard | plus",
        "kyc_status": "unverified | pending | verified | rejected",
        "account_status": "active | locked | closed",
        "two_factor_enabled": "0/1",
        "created_at": "sign-up time (UTC)",
    },
    "balances": {
        "customer_id": "customer id",
        "currency": "EUR, GBP, USD, BTC, ETH",
        "available_minor": "spendable amount in minor units",
        "held_minor": "reserved amount in minor units",
    },
    "transactions": {
        "id": "transaction id",
        "customer_id": "customer id",
        "type": "deposit | bank_withdrawal | card_purchase | crypto_buy | crypto_sell | "
        "crypto_send | crypto_receive | support_credit",
        "status": "pending | completed | failed | reversed | cancelled | on_hold",
        "amount_minor": "amount in minor units",
        "fee_minor": "fee in minor units",
        "currency": "currency code",
        "failure_reason": "why a failed transaction failed",
        "fee_refunded": "0/1",
        "disputed": "0/1",
        "created_at": "time (UTC)",
    },
    "disputes": {
        "id": "dispute id",
        "transaction_id": "disputed transaction",
        "customer_id": "customer id",
        "status": "open | ...",
        "created_at": "time (UTC)",
    },
    "tickets": {
        "id": "ticket id",
        "customer_id": "customer id",
        "channel": "chat | email",
        "status": "open | escalated | resolved",
        "queue": "general | security | compliance | disputes | privacy, when escalated",
        "created_at": "time (UTC)",
        "updated_at": "time (UTC)",
    },
    "approvals": {
        "id": "approval id",
        "action": "fee_refund | goodwill_credit",
        "customer_id": "customer id",
        "status": "pending | approved | rejected | used",
        "requested_by": "caller id of the requester",
        "decided_by": "caller id of the human who decided",
        "created_at": "time (UTC)",
        "decided_at": "time (UTC)",
    },
    "audit_log": {
        "at": "time (UTC)",
        "actor_id": "caller id",
        "actor_kind": "ai_agent | human_agent",
        "action": "e.g. fee_refund, lock_account, escalate_ticket",
        "customer_id": "customer id",
        "target_id": "transaction, ticket or approval id",
        "approval_id": "approval that allowed the action",
    },
}
NOTES = (
    "SQLite dialect. Amounts are integers in minor units: divide by 100 for EUR/GBP/USD, "
    "by 100000000 for BTC/ETH. Times are UTC text 'YYYY-MM-DD HH:MM:SS'. Columns not "
    "listed (names, emails, free text) can't be read. Aggregate where you can."
)
# Functions that touch files or the extension loader, denied even if compiled in.
DENIED_FUNCTIONS = frozenset({"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"})
MAX_ROWS = 200
TIME_LIMIT_S = 2.0


def _authorizer(
    action: int, arg1: str | None, arg2: str | None, _db: str | None, _trigger: str | None
) -> int:
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        # Subqueries and CTEs report the underlying table's columns, so they're
        # covered too. An empty column name reads no column data (COUNT(*)).
        if arg2 == "" or (arg1 in ALLOWED and arg2 in ALLOWED[arg1]):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        return (
            sqlite3.SQLITE_DENY if (arg2 or "").lower() in DENIED_FUNCTIONS else sqlite3.SQLITE_OK
        )
    if action == sqlite3.SQLITE_RECURSIVE:  # WITH RECURSIVE
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class QueryResult(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool = Field(description=f"True if more than {MAX_ROWS} rows matched.")


class Column(BaseModel):
    name: str
    description: str


class Table(BaseModel):
    name: str
    columns: list[Column]


class Schema(BaseModel):
    tables: list[Table]
    notes: str


SCHEMA = Schema(
    tables=[
        Table(name=t, columns=[Column(name=c, description=d) for c, d in cols.items()])
        for t, cols in ALLOWED.items()
    ],
    notes=NOTES,
)


class ReadOnlyDB:
    def __init__(self, path: Path, max_rows: int = MAX_ROWS, time_limit: float = TIME_LIMIT_S):
        if not path.exists():
            raise FileNotFoundError(path)
        self.path, self.max_rows, self.time_limit = path, max_rows, time_limit

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_authorizer)
        return conn

    def query(self, sql: str) -> QueryResult:
        deadline = time.monotonic() + self.time_limit
        stop: Callable[[], int] = lambda: int(time.monotonic() > deadline)  # noqa: E731
        conn = self._connect()
        try:
            conn.set_progress_handler(stop, 10_000)
            cur = conn.execute(sql)  # refuses more than one statement
            rows = cur.fetchmany(self.max_rows + 1)
            columns = [d[0] for d in cur.description or []]
        except sqlite3.DatabaseError as e:
            msg = str(e)
            if msg == "interrupted":
                msg = f"the query took longer than {self.time_limit:g}s; narrow it down"
            elif "prohibited" in msg or "not authorized" in msg:
                msg += " (only SELECT on the columns listed by describe_data is allowed)"
            raise ToolError(f"query_failed: {msg}") from None
        except sqlite3.ProgrammingError as e:
            raise ToolError(f"query_failed: {e}") from None
        finally:
            conn.close()
        truncated = len(rows) > self.max_rows
        rows = rows[: self.max_rows]
        return QueryResult(
            columns=columns,
            rows=[list(r) for r in rows],
            row_count=len(rows),
            truncated=truncated,
        )


def create_analytics_server(db: ReadOnlyDB) -> MCPServer[Any]:
    mcp: MCPServer[Any] = MCPServer(
        "acme-support-analytics",
        title="Acme Wallet support analytics (read-only)",
        instructions="Read-only SQL over Acme Wallet's support data, without personal data. "
        "Call describe_data first.",
        version="0.2.0",
    )
    read = ToolAnnotations(read_only_hint=True, open_world_hint=False, idempotent_hint=True)

    @mcp.tool(annotations=read)
    async def describe_data() -> Annotated[CallToolResult, Schema]:
        """The tables and columns you may query, with their meanings."""
        return compact(SCHEMA)

    @mcp.tool(annotations=read)
    async def run_sql(
        query: Annotated[str, Field(min_length=6, max_length=4000, description="One SELECT.")],
    ) -> Annotated[CallToolResult, QueryResult]:
        """Run one read-only SELECT (SQLite). At most 200 rows and 2 seconds; prefer
        aggregates (COUNT, SUM, GROUP BY) over listing rows."""
        return compact(await asyncio.to_thread(db.query, query))

    return mcp


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="cx-mcp-analytics", description=__doc__.splitlines()[0])
    p.add_argument("--db", type=Path, default=Path("cx-dev.db"), help="SQLite file")
    args = p.parse_args(argv)
    create_analytics_server(ReadOnlyDB(args.db)).run("stdio")


if __name__ == "__main__":
    main()
