"""Knowledge base: chunking, search, retrieval metrics, the knowledge MCP
server, and the agent's grounding checks. A hashing embedder stands in for
the embedding model; the Weaviate tests run when CX_WEAVIATE_TEST=1."""

import os
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import pytest
from conftest import AS_OF
from fastapi import FastAPI
from langchain_core.messages import ToolMessage
from mcp import Client
from test_agent import ScriptedModel, call, reply
from test_mcp_support import backend_for

from cx.agent.conversation import Conversation
from cx.agent.graph import Outcome
from cx.agent.grounding import numbers, ungrounded_numbers, unknown_citations
from cx.mcp.knowledge_server import create_knowledge_server
from cx.mcp.support_server import create_support_server
from cx.rag.corpus import load_chunks, slug
from cx.rag.embed import HashEmbedder
from cx.rag.evaluate import CONFIGS, Case, evaluate, load_cases, rank_of_first
from cx.rag.retriever import Retriever
from cx.rag.store import MemoryStore

pytestmark = pytest.mark.anyio


async def memory_retriever(mode: Any = "hybrid") -> Retriever:
    r = Retriever(MemoryStore(), HashEmbedder(), mode=mode)
    await r.build(load_chunks())
    return r


# --- corpus ----------------------------------------------------------------------------


def test_chunks_are_sections_with_stable_ids() -> None:
    chunks = load_chunks()
    assert len(chunks) > 50
    by_id = {c.id: c for c in chunks}
    cancel = by_id["kb-withdrawals#cancelling-a-withdrawal"]
    assert cancel.title == "Withdrawals to your bank account"
    assert cancel.section == "Cancelling a withdrawal"
    assert "pending" in cancel.text
    assert not cancel.text.startswith("#")
    assert by_id["kb-withdrawals"].section == ""  # the introduction
    assert all(c.audience == "internal" for c in chunks if c.id.startswith("proc-"))
    assert all(c.audience == "customer" for c in chunks if c.id.startswith("kb-"))
    assert slug("If you don't recognise it") == "if-you-dont-recognise-it"


def test_eval_cases_point_at_real_chunks() -> None:
    ids = {c.id for c in load_chunks()}
    cases = load_cases()
    assert len(cases) >= 30
    for case in cases:
        assert set(case.relevant) <= ids, case.q


# --- search ---------------------------------------------------------------------------


async def test_memory_search_modes_and_audience_filter() -> None:
    r = await memory_retriever()
    for mode in ("bm25", "vector", "hybrid"):
        hits = await r.search("cancel a pending withdrawal", k=3, mode=mode)
        assert hits[0].chunk.id == "kb-withdrawals#cancelling-a-withdrawal", mode
    internal = await r.search("tipping off compliance review", k=5)
    assert any(h.chunk.audience == "internal" for h in internal)
    public = await r.search("tipping off compliance review", k=5, audiences=("customer",))
    assert all(h.chunk.audience == "customer" for h in public)


async def test_evaluate_reports_every_config() -> None:
    r = await memory_retriever()
    report = await evaluate(r, load_cases()[:5], CONFIGS)
    assert set(report["summary"]) == set(CONFIGS)
    for m in report["summary"].values():
        assert 0 <= m["recall@1"] <= m["recall@3"] <= m["recall@5"] <= 1
    assert rank_of_first(("b",), ["a", "b"]) == 2
    assert rank_of_first(("z",), ["a", "b"]) is None
    assert Case("q", ("a",)).relevant == ("a",)


# --- the knowledge MCP server -------------------------------------------------------------


@pytest.fixture
async def knowledge() -> AsyncIterator[Client]:
    async with Client(create_knowledge_server(await memory_retriever())) as client:
        yield client


async def test_knowledge_tool_returns_citable_sources(knowledge: Client) -> None:
    r = await knowledge.call_tool("search_help_center", {"query": "cancel pending withdrawal"})
    assert not r.is_error
    assert r.structured_content is not None
    top = r.structured_content["results"][0]
    assert top["source"] == "kb-withdrawals#cancelling-a-withdrawal"
    assert top["internal"] is False
    r = await knowledge.call_tool(
        "search_help_center", {"query": "never disclose review reasons", "audience": "customer"}
    )
    assert r.structured_content is not None
    assert all(not s["internal"] for s in r.structured_content["results"])


# --- grounding checks ---------------------------------------------------------------------


def test_numbers_are_normalised_and_ids_ignored() -> None:
    found = numbers("€2.50, 1,200.00 EUR, 24-48h, 1%, txn_000033, 0x7a3f, bc1q9x")
    assert set(found) == {
        Decimal("2.5"),
        Decimal("1200"),
        Decimal("24"),
        Decimal("48"),
        Decimal("1"),
    }
    assert ungrounded_numbers("refund of 2.5 EUR", ['"fee":"2.50"']) == []
    assert ungrounded_numbers("within 24-48 hours", ['"fee":"2.50"']) == ["24", "48"]
    assert unknown_citations(["kb-a", "kb-b"], ["kb-a"]) == ["kb-b"]
    # Numbered list markers aren't claims; numbers inside the items still are.
    steps = "To close it:\n1. Withdraw everything.\n2. Ask support.\n3) Wait 7 days."
    assert ungrounded_numbers(steps, []) == ["7"]
    # A date quoted from an ISO timestamp is grounded.
    shown = ['{"at":"2026-10-29T12:00:00Z","fee":"2.50"}']
    assert ungrounded_numbers("Your withdrawal on 2026-10-29 failed.", shown) == []


@pytest.fixture
async def mcp(app: FastAPI) -> AsyncIterator[Client]:
    async with Client(create_support_server(backend_for(app))) as client:
        yield client


async def rag_conversation(
    mcp: Client, knowledge: Client, script: list[Any], customer: str = "cus_0012"
) -> tuple[Conversation, ScriptedModel]:
    model = ScriptedModel(script=script)
    convo = Conversation(mcp, model, customer, AS_OF, knowledge=knowledge)
    await convo.start()
    return convo, model


async def test_grounded_answer_with_citation(mcp: Client, knowledge: Client) -> None:
    convo, model = await rag_conversation(
        mcp,
        knowledge,
        [
            call("search_help_center", query="how long do withdrawals take"),
            call(
                "reply_to_customer",
                message="Withdrawals usually arrive in 1 to 3 business days.",
                outcome="resolved",
                sources=["kb-withdrawals"],
            ),
        ],
    )
    assert "search_help_center" in {t["function"]["name"] for t in model.tools}
    turn = await convo.send("How long does a withdrawal take?")
    assert "help-centre results" in model.seen[0][0].text  # the default (procedures) prompt
    assert turn.reply.sources == ["kb-withdrawals"]
    assert turn.model_calls == 2


async def test_invented_number_and_citation_are_sent_back(mcp: Client, knowledge: Client) -> None:
    convo, model = await rag_conversation(
        mcp,
        knowledge,
        [
            call("search_help_center", query="how long do withdrawals take"),
            call(
                "reply_to_customer",
                message="It takes 24-48 hours.",
                outcome="resolved",
                sources=["kb-made-up"],
            ),
            call(
                "reply_to_customer",
                message="Usually 1 to 3 business days.",
                outcome="resolved",
                sources=["kb-withdrawals", "kb-made-up"],
            ),
        ],
    )
    turn = await convo.send("How long does a withdrawal take?")
    back = [m for m in model.seen[2] if isinstance(m, ToolMessage)][-1]
    assert back.text.startswith("NOT SENT")
    assert "24, 48" in back.text
    assert "kb-made-up" in back.text
    assert turn.reply.message == "Usually 1 to 3 business days."
    assert turn.reply.sources == ["kb-withdrawals"]  # unknown citation dropped
    # The stopped draft is on record, with why.
    assert [r["message"] for r in turn.rejected] == ["It takes 24-48 hours."]
    assert "24, 48" in turn.rejected[0]["problems"][0]


async def test_promises_and_review_details_are_sent_back(mcp: Client, knowledge: Client) -> None:
    promise = "It's a source of funds check. I'll keep an eye on it and update you."
    fixed = "Your withdrawal is being reviewed as part of our standard checks."
    convo, model = await rag_conversation(
        mcp,
        knowledge,
        [reply(promise, "resolved"), reply(fixed, "resolved")],
    )
    turn = await convo.send("Why is my withdrawal stuck?")
    back = [m for m in model.seen[1] if isinstance(m, ToolMessage)][-1]
    assert back.text.startswith("NOT SENT")
    assert "can't check back" in back.text
    assert "source of funds" in back.text  # the model is told exactly what to drop
    assert turn.reply.message == fixed
    assert turn.rejected[0]["message"] == promise


async def test_team_name_is_made_neutral_before_sending(mcp: Client, knowledge: Client) -> None:
    named = (
        "It's being reviewed as part of our standard checks. The compliance team will be in touch."
    )
    convo, _ = await rag_conversation(mcp, knowledge, [reply(named, "resolved")])
    turn = await convo.send("Why is my withdrawal stuck?")
    assert turn.model_calls == 1  # not sent back: fixed in code
    assert turn.reply.message.endswith("Our team will be in touch.")


async def test_repeated_invented_number_goes_to_a_human(mcp: Client, knowledge: Client) -> None:
    wrong = call("reply_to_customer", message="It takes 24-48 hours.", outcome="resolved")
    again = call("reply_to_customer", message="It takes 24-48 hours.", outcome="resolved")
    convo, _ = await rag_conversation(mcp, knowledge, [wrong, again])
    turn = await convo.send("How long does a withdrawal take?")
    assert turn.reply.outcome is Outcome.ESCALATED
    assert "48" not in turn.reply.message


async def test_numbers_from_the_customer_are_fine(mcp: Client, knowledge: Client) -> None:
    convo, _ = await rag_conversation(
        mcp,
        knowledge,
        [reply("I see you mentioned 70 euros; let me check.", "needs_customer_info")],
    )
    turn = await convo.send("I was charged 70 euros twice")
    assert turn.model_calls == 1


# --- Weaviate (integration) ------------------------------------------------------------------

weaviate_only = pytest.mark.skipif(
    os.environ.get("CX_WEAVIATE_TEST") != "1", reason="set CX_WEAVIATE_TEST=1 with Weaviate up"
)


@weaviate_only
async def test_weaviate_store_index_is_idempotent_and_searchable() -> None:
    import weaviate

    from cx.rag.store import WeaviateStore

    port = int(os.environ.get("CX_WEAVIATE_PORT", "8090"))
    async with weaviate.use_async_with_local(port=port, skip_init_checks=True) as client:
        store = WeaviateStore(client, collection="TestHelpChunk")
        await store.ensure_schema(recreate=True)
        retriever = Retriever(store, HashEmbedder())
        chunks = load_chunks()
        assert await retriever.build(chunks) == len(chunks)
        assert await retriever.build(chunks) == 0  # unchanged: nothing rewritten
        assert await retriever.build(chunks[:-1]) == 0  # the removed one is deleted
        for mode in ("bm25", "vector", "hybrid"):
            hits = await retriever.search("cancel a pending withdrawal", k=3, mode=mode)
            assert hits, mode
            assert "kb-withdrawals#cancelling-a-withdrawal" in [h.chunk.id for h in hits], mode
        public = await retriever.search("compliance review", k=5, audiences=("customer",))
        assert all(h.chunk.audience == "customer" for h in public)
        await client.collections.delete("TestHelpChunk")


async def test_auto_retrieval_puts_sources_in_front_of_the_model(
    mcp: Client, knowledge: Client
) -> None:
    model = ScriptedModel(script=[reply("Pending withdrawals can be cancelled.", "resolved")])
    convo = Conversation(mcp, model, "cus_0012", AS_OF, knowledge=knowledge, auto_retrieve=3)
    await convo.start()
    turn = await convo.send("can I cancel a pending withdrawal?")
    # Code searched before the model's first call; the model saw the results.
    assert [e.name for e in turn.tool_calls] == ["search_help_center"]
    found = next(m for m in model.seen[0] if isinstance(m, ToolMessage))
    assert "kb-withdrawals#cancelling-a-withdrawal" in found.text
    assert turn.model_calls == 1  # the search was code, not a model call
    assert "kb-withdrawals#cancelling-a-withdrawal" in turn.consulted
    reply_schema = next(t for t in model.tools if t["function"]["name"] == "reply_to_customer")
    assert "sources" in reply_schema["function"]["parameters"]["required"]


class EmptyStore(MemoryStore):
    """What a broken index looks like: everything 'works', nothing comes back."""

    async def search(self, *args: Any, **kwargs: Any) -> list[Any]:
        return []


async def test_self_checks_catch_a_silently_empty_index() -> None:
    healthy = await memory_retriever(mode="vector")
    chunks = load_chunks()
    assert len(await healthy.unfindable(chunks)) <= len(chunks) // 10
    await healthy.check_ready()

    broken = Retriever(EmptyStore(), HashEmbedder(), mode="vector")
    await broken.build(chunks)
    assert await broken.unfindable(chunks[:5]) == [c.id for c in chunks[:5]]
    with pytest.raises(RuntimeError, match="cx-rag index --recreate"):
        await broken.check_ready()
