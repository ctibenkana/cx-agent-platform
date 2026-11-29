"""HTTP client for the support API, used by the MCP servers.

One tool call is one logical action, so each write gets one Idempotency-Key.
If the HTTP request fails in transit (timeout, dropped connection, 5xx) or
the backend says the same request is still running, the client retries with
the *same* key: the backend then replays the first answer instead of acting
twice. A new tool call (the model deciding to try again) gets a new key, and
the backend's own state checks (e.g. "already refunded") stop duplicates.
"""

import asyncio
import uuid
from dataclasses import dataclass
from typing import Any

import httpx

RETRYABLE_STATUS = frozenset({502, 503, 504})


@dataclass
class BackendError(Exception):
    """A refusal or failure from the support API, in the API's own words."""

    status: int
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


class BackendClient:
    def __init__(
        self,
        http: httpx.AsyncClient,
        token: str,
        *,
        retries: int = 3,
        backoff: float = 0.2,
    ) -> None:
        self._http = http
        self._headers = {"Authorization": f"Bearer {token}"}
        self._retries = retries
        self._backoff = backoff

    @classmethod
    def connect(cls, base_url: str, token: str, timeout: float = 10.0) -> "BackendClient":
        return cls(httpx.AsyncClient(base_url=base_url, timeout=timeout), token)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def get(self, path: str, **params: Any) -> Any:
        query = {k: v for k, v in params.items() if v is not None}
        return await self._send("GET", path, params=query)

    async def post(self, path: str, body: dict[str, Any] | None = None) -> Any:
        key = f"mcp-{uuid.uuid4()}"
        return await self._send("POST", path, json=body, headers={"Idempotency-Key": key})

    async def _send(self, method: str, path: str, **kwargs: Any) -> Any:
        headers = {**self._headers, **kwargs.pop("headers", {})}
        last: Exception | None = None
        for attempt in range(self._retries + 1):
            if attempt:
                await asyncio.sleep(self._backoff * 2 ** (attempt - 1))
            try:
                r = await self._http.request(method, path, headers=headers, **kwargs)
            except httpx.TransportError as e:  # timeouts, connection errors
                last = e
                continue
            if r.status_code in RETRYABLE_STATUS:
                last = BackendError(r.status_code, "backend_unavailable", r.text[:200])
                continue
            if r.is_success:
                return r.json()
            try:
                err = r.json()["error"]
                error = BackendError(r.status_code, err["code"], err["message"])
            except (ValueError, KeyError, TypeError):
                error = BackendError(r.status_code, "backend_error", r.text[:200])
            if error.code == "request_in_progress":
                last = error
                continue
            raise error
        if isinstance(last, BackendError):
            raise last
        raise BackendError(
            503, "backend_unreachable", f"The support API did not answer ({last!r}); try later."
        )
