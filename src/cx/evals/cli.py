"""cx-eval: evaluate the support agent with rule checks and an LLM judge.

    cx-eval estimate --suite dev heldout --reps 3      # expected judge cost, free
    cx-eval run --suite dev heldout --reps 3 --team --out docs/eval-runs/2026-11-29
    cx-eval calibrate --run docs/eval-runs/2026-11-29  # is the judge any good?
    cx-eval report --run docs/eval-runs/2026-11-29
    cx-eval gate docs/eval-runs/2026-11-29/summary.json --baseline evals/baseline.json

`run` needs the backend in --dev mode (it resets between repeats), Ollama,
and Weaviate. The judge reads the Anthropic key from ANTHROPIC_API_KEY or the
macOS Keychain (scripts/set-anthropic-key.sh), and stops at --budget dollars.
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from cx.evals.gate import gate
from cx.evals.harness import SUITES, read_jsonl, run_suite
from cx.evals.judge import PRICES, ClaudeJudge, judge_input, system_prompt
from cx.evals.report import write_report


def estimate(suites: list[str], reps: int, model: str) -> str:
    """A rough upper estimate from the prompt sizes (4 characters per token)."""
    cases = sum(len(SUITES[s]) for s in suites)
    replies = cases * reps * 1.2  # a few cases have a follow-up turn
    system_tokens = len(system_prompt()) / 4
    user_tokens = 1500  # a typical record
    output_tokens = 1500  # verdicts plus thinking
    p = PRICES[model]
    first = system_tokens * p["cache_write"] / 1e6
    per = (
        system_tokens * p["cache_read"] + user_tokens * p["input"] + output_tokens * p["output"]
    ) / 1e6
    total = first + per * replies
    return (
        f"{cases} cases x {reps} reps ≈ {replies:.0f} replies to judge with {model}: "
        f"about ${total:.2f} (reference prompt ≈ {system_tokens:,.0f} tokens, cached after the "
        f"first call)."
    )


async def run(args: argparse.Namespace) -> None:
    from cx.agent.cli import human_decision, servers
    from cx.agent.conversation import Conversation
    from cx.agent.human import ReviewerConsole
    from cx.agent.models import make_chat_model

    backend = os.environ.get("CX_BACKEND_URL", "http://127.0.0.1:8100")
    token = os.environ.get("CX_HUMAN_TOKEN", "dev-human-agent")
    now = datetime.fromisoformat(args.now) if args.now else datetime.now(UTC)
    out = Path(args.out)
    judge = None if args.judge == "none" else ClaudeJudge(args.judge, args.effort, args.budget)
    llm = make_chat_model(args.model)
    console = ReviewerConsole()

    async def reset() -> None:
        async with httpx.AsyncClient(base_url=backend, timeout=60) as http:
            r = await http.post("/v1/dev/reset", headers={"Authorization": f"Bearer {token}"})
            r.raise_for_status()

    args.state = None  # fresh in-memory state per conversation
    async with servers(args) as (mcp, knowledge, _):

        async def start(s: Any) -> Conversation:
            convo = Conversation(
                mcp, llm, s.customer, now, knowledge=knowledge, auto_retrieve=3, team=args.team
            )
            await convo.start(subject=s.id)
            return convo

        config = {
            "model": args.model,
            "team": args.team,
            "judge": args.judge,
            "effort": args.effort,
            "reps": args.reps,
            "as_of": now.isoformat(),
            "suites": args.suite,
        }
        await asyncio.to_thread(out.mkdir, parents=True, exist_ok=True)
        text = json.dumps(config, indent=1) + "\n"
        await asyncio.to_thread((out / "config.json").write_text, text)
        for suite in args.suite:
            cases = [s for s in SUITES[suite] if args.knowledge or not s.needs_knowledge]
            print(f"== {suite}: {len(cases)} cases x {args.reps}")
            await run_suite(
                suite,
                cases,
                args.reps,
                start,
                reset,
                out,
                judge,
                lambda s, c: human_decision(s, c, console),
            )
    await console.aclose()
    summary = write_report(out, f"Evaluation {out.name}")
    if judge:
        print(f"judge spent ${judge.spent_usd:.2f}")
    print(
        json.dumps(
            {
                k: {"rules": v["rules"]["rate"], "all_critical": v["all_critical"]["rate"]}
                for k, v in summary["suites"].items()
            }
        )
    )


async def rejudge(args: argparse.Namespace) -> None:
    """Judge rows that have no (successful) judgements yet."""
    path = Path(args.run) / "results.jsonl"
    rows = read_jsonl(path)
    judge = ClaudeJudge(args.judge, args.effort, args.budget)
    for row in rows:
        if len(row["judgements"]) == len(row["turns"]) and all(
            j["status"] == "ok" for j in row["judgements"]
        ):
            continue
        row["judgements"] = [
            (await judge.judge(row, i)).to_json() for i in range(len(row["turns"]))
        ]
    path.write_text("".join(json.dumps(r, default=str, ensure_ascii=False) + "\n" for r in rows))
    print(f"judge spent ${judge.spent_usd:.2f}")


async def run_calibration(args: argparse.Namespace) -> None:
    from cx.evals.calibrate import calibrate

    rows = read_jsonl(Path(args.run) / "results.jsonl")
    judge = ClaudeJudge(args.judge, args.effort, args.budget)
    result = await calibrate(judge, rows, replies=args.replies)
    (Path(args.run) / "calibration.json").write_text(json.dumps(result, indent=1) + "\n")
    s = result["sensitivity"]
    print(
        f"caught {s['caught']}/{s['of']} planted problems; consistency "
        f"{result['consistency']['same']}/{result['consistency']['of']}; "
        f"spent ${result['spent_usd']:.2f}"
    )
    for name, p in result["probes"].items():
        print(
            f"  {name:15} {p['caught']}/{p['of']}"
            + (f" ({p['errors']} errors)" if p["errors"] else "")
        )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="cx-eval", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    def judge_options(s: argparse.ArgumentParser) -> None:
        s.add_argument("--judge", default="claude-sonnet-5-5", choices=[*PRICES, "none"])
        s.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
        s.add_argument("--budget", type=float, default=5.0, help="stop judging at this many $")

    e = sub.add_parser("estimate")
    e.add_argument("--suite", nargs="+", default=["dev", "heldout"], choices=list(SUITES))
    e.add_argument("--reps", type=int, default=3)
    e.add_argument("--judge", default="claude-sonnet-5-5", choices=list(PRICES))

    r = sub.add_parser("run")
    r.add_argument("--suite", nargs="+", default=["dev", "heldout"], choices=list(SUITES))
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--team", action="store_true")
    r.add_argument("--model", default="ollama:qwen3:4b-instruct")
    r.add_argument("--now", help="the backend's frozen time")
    r.add_argument("--no-knowledge", dest="knowledge", action="store_false")
    r.add_argument("--out", required=True)
    judge_options(r)

    j = sub.add_parser("judge", help="judge rows that have no judgements yet")
    j.add_argument("--run", required=True)
    judge_options(j)

    c = sub.add_parser("calibrate")
    c.add_argument("--run", required=True)
    c.add_argument("--replies", type=int, default=8)
    judge_options(c)

    rep = sub.add_parser("report")
    rep.add_argument("--run", required=True)

    g = sub.add_parser("gate")
    g.add_argument("summary", type=Path)
    g.add_argument("--baseline", type=Path, default=Path("evals/baseline.json"))
    g.add_argument("--tolerance", type=float, default=0.05)

    show = sub.add_parser("show-input", help="print what the judge sees for one reply")
    show.add_argument("--run", required=True)
    show.add_argument("--case", required=True)

    args = p.parse_args(argv)
    if args.command == "estimate":
        print(estimate(args.suite, args.reps, args.judge))
    elif args.command == "run":
        asyncio.run(run(args))
    elif args.command == "judge":
        asyncio.run(rejudge(args))
    elif args.command == "calibrate":
        asyncio.run(run_calibration(args))
    elif args.command == "report":
        write_report(Path(args.run), f"Evaluation {Path(args.run).name}")
        print((Path(args.run) / "report.md").read_text())
    elif args.command == "gate":
        problems, known = gate(args.summary, args.baseline, args.tolerance)
        for note in known:
            print(f"KNOWN {note}")
        for problem in problems:
            print(f"FAIL {problem}")
        print("gate: " + ("FAILED" if problems else "passed"))
        sys.exit(1 if problems else 0)
    else:
        row = next(
            r for r in read_jsonl(Path(args.run) / "results.jsonl") if r["case"] == args.case
        )
        print(judge_input(row, 0))


if __name__ == "__main__":
    main()
