import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from cx.backend.app import create_app
from cx.backend.auth import DEV_TOKENS, Callers
from cx.backend.db import create_schema, make_engine, make_sessionmaker
from cx.backend.seed import seed

AS_OF = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)


# Async tests run on anyio's pytest plugin (bundled with anyio), which keeps an
# async fixture's setup and teardown in one task, as MCP's task groups require.
# Each async test module sets `pytestmark = pytest.mark.anyio`.
@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Client:
    """An API client acting as one caller; writes get a fresh Idempotency-Key
    unless one is given."""

    def __init__(self, http: httpx.AsyncClient, token: str | None):
        self.http = http
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    async def get(self, path: str, **params: Any) -> httpx.Response:
        return await self.http.get(path, params=params, headers=self.headers)

    async def post(
        self, path: str, json: dict[str, Any] | None = None, key: str | None = None
    ) -> httpx.Response:
        headers = {**self.headers, "Idempotency-Key": key or str(uuid.uuid4())}
        return await self.http.post(path, json=json, headers=headers)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "cx.db"


@pytest.fixture
async def app(db_path: Path) -> AsyncIterator[FastAPI]:
    """The support API on a freshly seeded SQLite file."""
    engine = make_engine(f"sqlite+aiosqlite:///{db_path}")
    sessionmaker = make_sessionmaker(engine)
    await create_schema(engine)
    await seed(sessionmaker, AS_OF, filler=20)
    yield create_app(sessionmaker, Callers.from_tokens(DEV_TOKENS), clock=lambda: AS_OF)
    await engine.dispose()


@pytest.fixture
async def http(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


@pytest.fixture
def ai(http: httpx.AsyncClient) -> Client:
    return Client(http, "dev-ai-agent")


@pytest.fixture
def human(http: httpx.AsyncClient) -> Client:
    return Client(http, "dev-human-agent")


@pytest.fixture
def anon(http: httpx.AsyncClient) -> Client:
    return Client(http, None)


async def txn_of(client: Client, customer_id: str, **filters: str) -> dict[str, Any]:
    """The newest transaction of a customer matching the filters."""
    r = await client.get(f"/v1/customers/{customer_id}/transactions", limit=1, **filters)
    assert r.status_code == 200, r.text
    items: list[dict[str, Any]] = r.json()["items"]
    assert items, f"no transaction for {customer_id} with {filters}"
    return items[0]


async def find_txn(client: Client, customer_id: str, description: str) -> dict[str, Any]:
    """A customer's transaction by its exact description (scenario transactions
    have unique ones)."""
    offset = 0
    while True:
        r = await client.get(f"/v1/customers/{customer_id}/transactions", limit=100, offset=offset)
        page = r.json()
        for t in page["items"]:
            if t["description"] == description:
                return dict(t)
        if not page["has_more"]:
            raise AssertionError(f"{customer_id} has no transaction {description!r}")
        offset += 100


def error_code(r: httpx.Response) -> str:
    code: str = r.json()["error"]["code"]
    return code
