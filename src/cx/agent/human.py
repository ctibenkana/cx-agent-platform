"""The human reviewer's side: list and decide approval requests in the
support API, as a human agent (CX_HUMAN_TOKEN). Humans don't go through MCP:
this is their own console."""

import os
import uuid
from typing import Any

import httpx


class ReviewerConsole:
    def __init__(self, base_url: str | None = None, token: str | None = None) -> None:
        token = token or os.environ.get("CX_HUMAN_TOKEN", "dev-human-agent")
        self._http = httpx.AsyncClient(
            base_url=base_url or os.environ.get("CX_BACKEND_URL", "http://127.0.0.1:8100"),
            headers={"Authorization": f"Bearer {token}"},
            timeout=10,
        )

    async def pending(self) -> list[dict[str, Any]]:
        r = await self._http.get("/v1/approvals")
        r.raise_for_status()
        result: list[dict[str, Any]] = r.json()
        return result

    async def decide(self, approval_id: str, approve: bool, note: str) -> dict[str, Any]:
        r = await self._http.post(
            f"/v1/approvals/{approval_id}/decision",
            json={"approve": approve, "note": note},
            headers={"Idempotency-Key": f"console-{uuid.uuid4()}"},
        )
        if r.is_error:
            raise RuntimeError(r.json().get("error", {}).get("message", r.text))
        result: dict[str, Any] = r.json()
        return result

    async def aclose(self) -> None:
        await self._http.aclose()
