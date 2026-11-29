"""The web console's API: live chat (a scripted model stands in), the
reviewer queue resuming a paused chat, and the recorded-run views."""

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import AS_OF, txn_of
from conftest import Client as ApiClient
from fastapi import FastAPI
from mcp import Client
from test_agent import ScriptedModel, call, reply
from test_mcp_support import backend_for
from test_team import router

from cx.agent.conversation import Conversation
from cx.mcp.support_server import create_support_server
from cx.web.app import Services, create_web_app
from cx.web.runs import AGENT_RUNS, all_runs, label_of

pytestmark = pytest.mark.anyio


class BackendReviewer:
    """The reviewer console, talking to the in-process support API."""

    def __init__(self, human: ApiClient) -> None:
        self.human = human

    async def pending(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = (await self.human.get("/v1/approvals")).json()
        return result

    async def decide(self, approval_id: str, approve: bool, note: str) -> dict[str, Any]:
        r = await self.human.post(
            f"/v1/approvals/{approval_id}/decision", {"approve": approve, "note": note}
        )
        if r.is_error:
            raise RuntimeError(r.json()["error"]["message"])
        result: dict[str, Any] = r.json()
        return result


@pytest.fixture
async def mcp(app: FastAPI) -> AsyncIterator[Client]:
    async with Client(create_support_server(backend_for(app))) as client:
        yield client


async def console(services: Services) -> httpx.AsyncClient:
    web = create_web_app(services)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=web), base_url="http://web")


async def test_page_and_offline_views_need_no_model() -> None:
    async with await console(Services(None, None, unavailable_reason="Ollama not running")) as w:
        page = await w.get("/")
        assert page.status_code == 200
        assert 'data-tab="reviewer"' in page.text
        assert (await w.get("/static/app.js")).status_code == 200
        status = (await w.get("/api/status")).json()
        assert status == {"live_chat": False, "reason": "Ollama not running", "reviewer": False}
        r = await w.post("/api/chats", json={"customer_id": "cus_0001"})
        assert r.status_code == 503
        customers = (await w.get("/api/customers")).json()
        assert {c["id"] for c in customers} >= {"cus_0001", "cus_0017"}
        assert all(c["try"] for c in customers)


async def test_recorded_runs_and_replay() -> None:
    runs = all_runs()
    assert {r["step"] for r in runs} == {3, 4, 5}
    team = next(r for r in runs if r["name"] == "step5-team-run1")
    assert team["team"] is True
    assert team["passed"] <= team["passed_ignoring_citations"] <= team["scenarios"]
    assert {x["status"] for x in team["results"]} <= {"pass", "citation", "fail"}
    assert label_of("step4-E-procedures-auto") == (4, "Setup E: procedures auto")

    async with await console(Services(None, None, agent_runs=AGENT_RUNS)) as w:
        listed = (await w.get("/api/runs")).json()
        assert [r["name"] for r in listed] == [r["name"] for r in runs]
        one = (await w.get("/api/runs/step5-team-run1/large-fee-needs-approval")).json()
        assert one["scenario"] == "large-fee-needs-approval"
        assert len(one["turns"]) == 2  # the request, then the follow-up after approval
        assert (await w.get("/api/runs/..%2Fsecrets/x")).status_code == 404
        assert (await w.get("/api/runs/step5-team-run1/nope")).status_code == 404
        retrieval = (await w.get("/api/retrieval")).json()
        assert set(retrieval["summary"]) >= {"bm25", "vector"}
        assert "misses@3" not in retrieval["summary"]["vector"]


async def test_live_chat_pauses_for_the_reviewer_and_resumes(
    mcp: Client, ai: ApiClient, human: ApiClient, tmp_path: Path
) -> None:
    big = await txn_of(ai, "cus_0002", status="failed")
    model = ScriptedModel(
        script=[
            call("refund_fee", transaction_id=big["id"]),
            call(
                "request_fee_refund_approval",
                transaction_id=big["id"],
                reason="Failed withdrawal; 35.00 fee charged.",
            ),
            reply("A colleague is reviewing your refund.", "pending_approval"),
            call("refund_fee", transaction_id=big["id"], approval_id="SET-BELOW"),
            reply("The 35.00 EUR fee has been refunded.", "resolved"),
        ]
    )

    async def start(customer_id: str, team: bool) -> Conversation:
        convo = Conversation(mcp, model, customer_id, AS_OF, team=team, router=router("payments"))
        await convo.start()
        return convo

    async with await console(Services(start, BackendReviewer(human))) as w:
        chat = (await w.post("/api/chats", json={"customer_id": "cus_0002", "team": True})).json()
        turn = (
            await w.post(f"/api/chats/{chat['id']}/messages", json={"text": "Refund my 35 fee"})
        ).json()
        approval_id = turn["waiting_for"]
        assert approval_id
        assert [c["name"] for c in turn["tool_calls"]] == [
            "refund_fee",
            "request_fee_refund_approval",
        ]
        assert turn["route"][0]["specialist"] == "payments"

        # Nothing to resume yet.
        assert (await w.post(f"/api/chats/{chat['id']}/resume")).json()["resumed"] is False

        queue = (await w.get("/api/approvals")).json()
        assert [a["id"] for a in queue] == [approval_id]
        model.script[0].tool_calls[0]["args"]["approval_id"] = approval_id
        bad = await w.post(
            f"/api/approvals/{approval_id}/decision", json={"approve": True, "note": ""}
        )
        assert bad.status_code == 422  # a note is required
        ok = await w.post(
            f"/api/approvals/{approval_id}/decision", json={"approve": True, "note": "Bank error."}
        )
        assert ok.json()["status"] == "approved"

        resumed = (await w.post(f"/api/chats/{chat['id']}/resume")).json()
        assert resumed["resumed"] is True
        assert [c["name"] for c in resumed["turn"]["tool_calls"]] == ["refund_fee"]
        history = (await w.get(f"/api/chats/{chat['id']}")).json()
        assert len(history["turns"]) == 2
        assert history["waiting_for"] is None
        assert (await w.get("/api/chats/tkt_nope")).status_code == 404
