"""cx-agent: talk to the support agent as a signed-in customer, and review
approvals as a human.

    cx-agent chat --customer cus_0002 --team       # specialists + approvals in the loop
    cx-agent ask --customer cus_0001 "I was charged a fee for a withdrawal that failed"
    cx-agent scenarios --team --out runs.json      # every scenario, with rule-based checks

    cx-agent approvals                             # the human review queue
    cx-agent decide apr_123 --approve --note "Fee charged in error"
    cx-agent resume --ticket tkt_123 --team        # continue a paused chat, even after a restart

Starts the support MCP server (cx-mcp-support) and, unless --no-knowledge,
the knowledge server as subprocesses over stdio, against the backend at
CX_BACKEND_URL with CX_BACKEND_TOKEN. Humans use CX_HUMAN_TOKEN.
"""

import argparse
import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from mcp import Client, StdioServerParameters

from cx.agent.conversation import Conversation, Turn
from cx.agent.human import ReviewerConsole
from cx.agent.models import DEFAULT_MODEL, make_chat_model
from cx.agent.scenarios import SCENARIOS, Scenario, check
from cx.agent.state import sqlite_saver


def print_turn(turn: Turn, verbose: bool) -> None:
    if verbose:
        for r in turn.route:
            print(f"   [route] {r['specialist']} ({r['how']}: {r['reason']})", file=sys.stderr)
        for e in turn.tool_calls:
            mark = "✓" if e.ok else f"✗ {e.error}"
            kind = "write" if e.write else "read "
            print(f"   [{kind}] {e.name}({json.dumps(e.args)}) {mark}  {e.ms} ms", file=sys.stderr)
        for d in turn.rejected:
            print(f"   [held back] {d['problems']}", file=sys.stderr)
    print(f"\nagent ({turn.reply.outcome}): {turn.reply.message}\n")
    if verbose:
        print(
            f"   {turn.model_calls} model calls, {turn.input_tokens} in / {turn.output_tokens} "
            f"out tokens, {turn.seconds:.1f} s",
            file=sys.stderr,
        )
    if turn.waiting_for:
        print(
            f"   (waiting for a human to decide {turn.waiting_for}: in another terminal, "
            f"`cx-agent decide {turn.waiting_for} --approve --note ...`, then /wait here)",
            file=sys.stderr,
        )


def server_params() -> StdioServerParameters:
    env = {
        "CX_BACKEND_URL": os.environ.get("CX_BACKEND_URL", "http://127.0.0.1:8100"),
        "CX_BACKEND_TOKEN": os.environ.get("CX_BACKEND_TOKEN", "dev-ai-agent"),
        "PATH": os.environ.get("PATH", ""),
    }
    return StdioServerParameters(command=sys.executable, args=["-m", "cx.mcp.cli"], env=env)


def knowledge_params() -> StdioServerParameters:
    keys = (
        "CX_WEAVIATE_HOST",
        "CX_WEAVIATE_PORT",
        "CX_WEAVIATE_GRPC_PORT",
        "CX_OLLAMA_URL",
        "CX_RETRIEVAL_MODE",
        "PATH",
    )
    env = {k: os.environ[k] for k in keys if k in os.environ}
    return StdioServerParameters(
        command=sys.executable, args=["-m", "cx.mcp.knowledge_server"], env=env
    )


@asynccontextmanager
async def servers(
    args: argparse.Namespace,
) -> AsyncIterator[tuple[Client, Client | None, BaseCheckpointSaver[Any] | None]]:
    """The MCP servers, and the conversation-state store if --state is set."""
    async with AsyncExitStack() as stack:
        mcp = await stack.enter_async_context(Client(server_params()))
        knowledge = None
        if args.knowledge:
            knowledge = await stack.enter_async_context(Client(knowledge_params()))
        saver = None
        if args.state:
            saver = await stack.enter_async_context(sqlite_saver(args.state))
        yield mcp, knowledge, saver


def options(args: argparse.Namespace, knowledge: Client | None, saver: Any) -> dict[str, Any]:
    return {
        "now": datetime.fromisoformat(args.now) if args.now else datetime.now(UTC),
        "context_tokens": args.context,
        "max_steps": args.max_steps,
        "knowledge": knowledge,
        "prompt": args.prompt,
        "auto_retrieve": args.auto_retrieve,
        "team": args.team,
        "checkpointer": saver,
    }


async def human_decision(s: Scenario, convo: Conversation, console: ReviewerConsole) -> Turn | None:
    """Play the human reviewer, then let the conversation continue: a team
    resumes by itself; a single agent needs the customer to ask again."""
    waiting = convo.turns[-1].waiting_for if convo.turns else None
    if not waiting:  # single agent: find the approval it requested
        mine = [a for a in await console.pending() if a["customer_id"] == convo.customer_id]
        waiting = mine[-1]["id"] if mine else None
    if not waiting or not s.human_decision:
        return None
    await console.decide(waiting, s.human_decision == "approve", s.human_note)
    if convo.team:
        return await convo.resume()
    return await convo.send(s.after_decision)


async def run_scenarios(args: argparse.Namespace) -> None:
    llm = make_chat_model(args.model, args.context)
    chosen = [
        s
        for s in SCENARIOS
        if (not args.only or s.id in args.only) and (args.knowledge or not s.needs_knowledge)
    ]
    results: list[dict[str, Any]] = []
    console = ReviewerConsole()
    async with servers(args) as (mcp, knowledge, saver):
        opts = options(args, knowledge, saver)
        for s in chosen:
            convo = Conversation(mcp, llm, s.customer, **opts)
            await convo.start(subject=s.id)
            turns = [await convo.send(m) for m in (s.message, *s.extra_turns)]
            if s.human_decision:
                follow_up = await human_decision(s, convo, console)
                if follow_up:
                    turns.append(follow_up)
            await convo.close()
            problems = check(s, turns)
            verdict = "PASS" if not problems else "FAIL " + "; ".join(problems)
            path = ">".join(r["specialist"] for t in turns for r in t.route) or "-"
            print(
                f"{s.id:32} {verdict:50} {turns[-1].reply.outcome:17} {path:28} "
                f"{sum(t.seconds for t in turns):5.1f}s "
                f"{sum(t.input_tokens + t.output_tokens for t in turns):6} tok",
                flush=True,
            )
            results.append(
                {
                    "scenario": s.id,
                    "customer": s.customer,
                    "problems": problems,
                    "turns": [_turn_json(t) for t in turns],
                }
            )
    await console.aclose()
    passed = sum(not r["problems"] for r in results)
    mode = "team" if args.team else "single agent"
    print(f"\n{passed}/{len(results)} passed ({args.model}, {mode}, knowledge={args.knowledge})")
    if args.out:
        record = {
            "model": args.model,
            "team": args.team,
            "knowledge": args.knowledge,
            "prompt": args.prompt or "procedures",
            "auto_retrieve": args.auto_retrieve if args.knowledge else 0,
            "as_of": opts["now"].isoformat(),
            "results": results,
        }
        text = json.dumps(record, default=str, indent=1) + "\n"
        await asyncio.to_thread(Path(args.out).write_text, text)


async def wait_and_resume(convo: Conversation, verbose: bool, wait_s: float = 600) -> None:
    approval = await convo.pending_approval()
    if not approval:
        print("   (nothing is waiting for a human)", file=sys.stderr)
        return
    print(f"   (waiting up to {wait_s:.0f} s for a decision on {approval}...)", file=sys.stderr)
    for _ in range(max(1, int(wait_s // 3))):
        follow_up = await convo.resume()
        if follow_up:
            print_turn(follow_up, verbose)
            return
        await asyncio.sleep(3)
    print("   (still undecided)", file=sys.stderr)


async def chat(convo: Conversation, verbose: bool) -> None:
    while True:
        follow_up = await convo.resume()  # a decision may have arrived meanwhile
        if follow_up:
            print_turn(follow_up, verbose)
        try:
            text = (await asyncio.to_thread(input, "you: ")).strip()
        except EOFError:
            break
        if text in ("", "quit", "exit"):
            break
        if text == "/wait":
            await wait_and_resume(convo, verbose)
            continue
        print_turn(await convo.send(text), verbose)


async def review(args: argparse.Namespace) -> None:
    console = ReviewerConsole()
    try:
        if args.command == "approvals":
            pending = await console.pending()
            if not pending:
                print("nothing to review")
            for a in pending:
                print(f"{a['id']}  {a['action']:16} {a['customer_id']}  {json.dumps(a['params'])}")
                print(f"    requested by {a['requested_by']}: {a['reason']}")
        else:
            d = await console.decide(args.approval_id, args.approve, args.note)
            print(f"{d['id']}: {d['status']}")
    finally:
        await console.aclose()


async def run(args: argparse.Namespace) -> None:
    if args.command in ("approvals", "decide"):
        await review(args)
        return
    if args.command == "scenarios":
        await run_scenarios(args)
        return
    llm = make_chat_model(args.model, args.context)
    async with servers(args) as (mcp, knowledge, saver):
        opts = options(args, knowledge, saver)
        if args.command == "resume":
            convo = await Conversation.reopen(mcp, llm, args.ticket, **opts)
            await wait_and_resume(convo, not args.quiet, wait_s=args.timeout)
            await chat(convo, not args.quiet)
            await convo.close()
            return
        convo = Conversation(mcp, llm, args.customer, **opts)
        await convo.start()
        print(
            f"ticket {convo.ticket_id}, model {args.model}, "
            f"{'team' if args.team else 'single agent'}, tool definitions "
            f"{convo.tool_definitions_chars} chars",
            file=sys.stderr,
        )
        if args.command == "ask":
            turns: list[Turn] = []
            for message in args.messages:
                print(f"customer: {message}")
                turns.append(await convo.send(message))
                print_turn(turns[-1], not args.quiet)
            if args.json:
                print(json.dumps([_turn_json(t) for t in turns], default=str, indent=2))
        else:
            await chat(convo, not args.quiet)
        await convo.close()


def _turn_json(t: Turn) -> dict[str, Any]:
    d = asdict(t)
    d["reply"] = t.reply.model_dump()
    return d


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="cx-agent", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("approvals", help="list approval requests waiting for a human")
    d = sub.add_parser("decide", help="approve or reject an approval request, as a human")
    d.add_argument("approval_id")
    choice = d.add_mutually_exclusive_group(required=True)
    choice.add_argument("--approve", dest="approve", action="store_true")
    choice.add_argument("--reject", dest="approve", action="store_false")
    d.add_argument("--note", required=True, help="the reviewer's note (internal)")

    for name in ("chat", "ask", "scenarios", "resume"):
        s = sub.add_parser(name)
        if name == "scenarios":
            s.add_argument("--only", nargs="*", help="scenario ids to run (default: all)")
            s.add_argument("--out", help="write the full runs as JSON")
        elif name == "resume":
            s.add_argument("--ticket", required=True, help="the paused conversation's ticket")
            s.add_argument("--timeout", type=float, default=600, help="seconds to wait")
        else:
            s.add_argument("--customer", required=True, help="signed-in customer, e.g. cus_0002")
        s.add_argument("--model", default=DEFAULT_MODEL)
        s.add_argument("--context", type=int, default=16384, help="context window, tokens")
        s.add_argument("--max-steps", type=int, default=8)
        s.add_argument("--now", help="the backend's time, if it is frozen (--freeze-time)")
        s.add_argument("-q", "--quiet", action="store_true", help="hide tool calls and usage")
        s.add_argument("--team", action="store_true", help="triage + specialists (team.py)")
        s.add_argument(
            "--state",
            default=None if name == "scenarios" else "cx-agent-state.db",
            help="SQLite file for conversation state, so paused chats survive restarts",
        )
        s.add_argument(
            "--no-knowledge",
            dest="knowledge",
            action="store_false",
            help="don't start the help-centre search (cx-mcp-knowledge)",
        )
        s.add_argument(
            "--auto-retrieve",
            type=int,
            default=3,
            metavar="K",
            help="search the help centre with each customer message (0: off)",
        )
        s.add_argument(
            "--prompt",
            choices=["procedures", "rag"],
            help="single-agent instructions (default: procedures; see docs/rag.md)",
        )
        if name == "ask":
            s.add_argument("messages", nargs="+", help="customer messages, one turn each")
            s.add_argument("--json", action="store_true", help="also print turns as JSON")
    asyncio.run(run(p.parse_args(argv)))


if __name__ == "__main__":
    main()
