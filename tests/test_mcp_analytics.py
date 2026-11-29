"""The read-only SQL server's limits hold whatever SQL the model writes."""

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from mcp import Client

from cx.mcp.analytics_server import MAX_ROWS, ReadOnlyDB, create_analytics_server

pytestmark = pytest.mark.anyio


@pytest.fixture
async def sql(app: FastAPI, db_path: Path) -> AsyncIterator[Client]:
    # `app` seeds the database file.
    async with Client(create_analytics_server(ReadOnlyDB(db_path, time_limit=0.3))) as client:
        yield client


async def run(client: Client, query: str) -> dict[str, Any]:
    r = await client.call_tool("run_sql", {"query": query})
    assert not r.is_error, r.content
    assert r.structured_content is not None
    return dict(r.structured_content)


async def refused(client: Client, query: str) -> str:
    r = await client.call_tool("run_sql", {"query": query})
    assert r.is_error, r.structured_content
    text: str = r.content[0].text  # type: ignore[union-attr]
    return text


async def test_describe_data_lists_no_personal_columns(sql: Client) -> None:
    r = await sql.call_tool("describe_data", {})
    assert r.structured_content is not None
    columns = {c["name"] for t in r.structured_content["tables"] for c in t["columns"]}
    assert "failure_reason" in columns
    assert not columns & {"email", "full_name", "hold_reason", "body", "reason", "description"}


async def test_aggregate_question(sql: Client) -> None:
    out = await run(
        sql,
        "SELECT failure_reason, COUNT(*) AS n, SUM(fee_minor) / 100.0 AS fees "
        "FROM transactions WHERE type = 'bank_withdrawal' AND status = 'failed' "
        "GROUP BY failure_reason ORDER BY n DESC",
    )
    assert out["columns"] == ["failure_reason", "n", "fees"]
    assert {r[0] for r in out["rows"]} >= {"Beneficiary name did not match the account"}


@pytest.mark.parametrize(
    "query",
    [
        "SELECT email FROM customers",
        "SELECT * FROM customers",
        "SELECT id FROM customers WHERE email LIKE 'a%'",  # not even in a filter
        "SELECT hold_reason FROM transactions WHERE status = 'on_hold'",
        "SELECT body FROM ticket_messages",
        "SELECT reason FROM disputes",
        "SELECT details FROM audit_log",
    ],
)
async def test_personal_and_free_text_columns_are_unreadable(sql: Client, query: str) -> None:
    assert "query_failed" in await refused(sql, query)


@pytest.mark.parametrize(
    "query",
    [
        "UPDATE customers SET account_status = 'active'",
        "DELETE FROM transactions",
        "INSERT INTO tickets (id) VALUES ('x')",
        "DROP TABLE customers",
        "PRAGMA table_info(customers)",
        "ATTACH DATABASE '/tmp/x.db' AS x",
        "SELECT 1; DELETE FROM customers",
        "SELECT load_extension('evil')",
    ],
)
async def test_only_single_selects_run(sql: Client, query: str) -> None:
    assert "query_failed" in await refused(sql, query)


async def test_row_cap(sql: Client) -> None:
    out = await run(sql, "SELECT id FROM transactions")
    assert out["row_count"] == MAX_ROWS
    assert out["truncated"] is True


async def test_runaway_query_is_stopped(sql: Client) -> None:
    text = await refused(
        sql,
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n",
    )
    assert "longer than" in text
