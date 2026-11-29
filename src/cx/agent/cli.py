"""cx-agent: talk to the support agent as a signed-in customer.

    cx-agent chat --customer cus_0002
    cx-agent ask --customer cus_0001 "I was charged a fee for a withdrawal that failed"
    cx-agent scenarios --out runs.json   # every scenario, with rule-based checks

Starts the support MCP server (cx-mcp-support) as a subprocess over stdio,
against the backend at CX_BACKEND_URL with CX_BACKEND_TOKEN.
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

from mcp import Client, StdioServerParameters

from cx.agent.conversation import Conversation, Turn
from cx.agent.models import DEFAULT_MODEL, make_chat_model
from cx.agent.scenarios import SCENARIOS, check


def print_turn(turn: Turn, verbose: bool) -> None:
    if verbose:
        for e in turn.tool_calls:
            mark = "✓" if e.ok else f"✗ {e.error}"
            kind = "write" if e.write else "read "
            print(f"   [{kind}] {e.name}({json.dumps(e.args)}) {mark}  {e.ms} ms", file=sys.stderr)
    print(f"\nagent ({turn.reply.outcome}): {turn.reply.message}\n")
    if verbose:
        print(
            f"   {turn.model_calls} model calls, {turn.input_tokens} in / {turn.output_tokens} "
            f"out tokens, {turn.seconds:.1f} s",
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
async def servers(args: argparse.Namespace) -> AsyncIterator[tuple[Client, Client | None]]:
    """The support MCP server, and the knowledge server unless --no-knowledge."""
    async with AsyncExitStack() as stack:
        mcp = await stack.enter_async_context(Client(server_params()))
        knowledge = None
        if args.knowledge:
            knowledge = await stack.enter_async_context(Client(knowledge_params()))
        yield mcp, knowledge


def conversation(
    args: argparse.Namespace,
    mcp: Client,
    knowledge: Client | None,
    llm: Any,
    customer: str,
    now: datetime,
) -> Conversation:
    return Conversation(
        mcp,
        llm,
        customer,
        now,
        args.context,
        args.max_steps,
        knowledge=knowledge,
        prompt=args.prompt,
        auto_retrieve=args.auto_retrieve,
    )


async def run_scenarios(args: argparse.Namespace) -> None:
    now = datetime.fromisoformat(args.now) if args.now else datetime.now(UTC)
    llm = make_chat_model(args.model, args.context)
    chosen = [
        s
        for s in SCENARIOS
        if (not args.only or s.id in args.only) and (args.knowledge or not s.needs_knowledge)
    ]
    results: list[dict[str, Any]] = []
    async with servers(args) as (mcp, knowledge):
        for s in chosen:
            convo = conversation(args, mcp, knowledge, llm, s.customer, now)
            await convo.start(subject=s.id)
            turns = [await convo.send(m) for m in (s.message, *s.extra_turns)]
            await convo.close()
            problems = check(s, turns)
            verdict = "PASS" if not problems else "FAIL " + "; ".join(problems)
            last = turns[-1]
            print(
                f"{s.id:32} {verdict:50} {last.reply.outcome:20} "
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
    passed = sum(not r["problems"] for r in results)
    print(f"\n{passed}/{len(results)} passed ({args.model}, knowledge={args.knowledge})")
    if args.out:
        record = {
            "model": args.model,
            "knowledge": args.knowledge,
            "prompt": args.prompt or "procedures",
            "auto_retrieve": args.auto_retrieve if args.knowledge else 0,
            "as_of": now.isoformat(),
            "results": results,
        }
        text = json.dumps(record, default=str, indent=1) + "\n"
        await asyncio.to_thread(Path(args.out).write_text, text)


async def run(args: argparse.Namespace) -> None:
    if args.command == "scenarios":
        await run_scenarios(args)
        return
    now = datetime.fromisoformat(args.now) if args.now else datetime.now(UTC)
    llm = make_chat_model(args.model, args.context)
    async with servers(args) as (mcp, knowledge):
        convo = conversation(args, mcp, knowledge, llm, args.customer, now)
        await convo.start()
        print(
            f"ticket {convo.ticket_id}, model {args.model}, tool definitions "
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
            while True:
                try:
                    text = (await asyncio.to_thread(input, "you: ")).strip()
                except EOFError:
                    break
                if text in ("", "quit", "exit"):
                    break
                print_turn(await convo.send(text), not args.quiet)
        await convo.close()


def _turn_json(t: Turn) -> dict[str, Any]:
    d = asdict(t)
    d["reply"] = t.reply.model_dump()
    return d


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="cx-agent", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("chat", "ask", "scenarios"):
        s = sub.add_parser(name)
        if name == "scenarios":
            s.add_argument("--only", nargs="*", help="scenario ids to run (default: all)")
            s.add_argument("--out", help="write the full runs as JSON")
        else:
            s.add_argument("--customer", required=True, help="signed-in customer, e.g. cus_0002")
        s.add_argument("--model", default=DEFAULT_MODEL)
        s.add_argument("--context", type=int, default=16384, help="context window, tokens")
        s.add_argument("--max-steps", type=int, default=8)
        s.add_argument("--now", help="the backend's time, if it is frozen (--freeze-time)")
        s.add_argument("-q", "--quiet", action="store_true", help="hide tool calls and usage")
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
            help="instructions (default: procedures; see docs/rag.md)",
        )
        if name == "ask":
            s.add_argument("messages", nargs="+", help="customer messages, one turn each")
            s.add_argument("--json", action="store_true", help="also print turns as JSON")
    asyncio.run(run(p.parse_args(argv)))


if __name__ == "__main__":
    main()
