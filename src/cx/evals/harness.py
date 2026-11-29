"""Run a suite: every case, R times, each from a freshly reset backend; check
the rules on what the agent did; ask the judge about every reply.

Output follows the eval checklist: results.jsonl holds one row per
(case, rep) that produced a conversation; errors.jsonl holds attempts that
never did (infrastructure failures are never scored as the agent's fault).
Judge failures (errors, refusals, a substitute model) are recorded on the
row with their status and left out of the judged rates.
"""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from cx.agent.conversation import Conversation, Turn
from cx.agent.scenarios import SCENARIOS, Scenario, check
from cx.evals.heldout import HELDOUT
from cx.evals.judge import BudgetExceeded, Judge

SUITES: dict[str, list[Scenario]] = {"dev": SCENARIOS, "heldout": HELDOUT}

StartConversation = Callable[[Scenario], Awaitable[Conversation]]
Reset = Callable[[], Awaitable[None]]
Decide = Callable[[Scenario, Conversation], Awaitable[Turn | None]]


def turn_json(t: Turn) -> dict[str, Any]:
    d = asdict(t)
    d["reply"] = t.reply.model_dump()
    return d


async def run_case(
    s: Scenario, start: StartConversation, decide: Decide | None
) -> tuple[list[Turn], list[str]]:
    convo = await start(s)
    turns = [await convo.send(m) for m in (s.message, *s.extra_turns)]
    if s.human_decision and decide is not None:
        follow_up = await decide(s, convo)
        if follow_up:
            turns.append(follow_up)
    await convo.close()
    return turns, check(s, turns)


async def run_suite(
    suite: str,
    cases: list[Scenario],
    reps: int,
    start: StartConversation,
    reset: Reset,
    out_dir: Path,
    judge: Judge | None = None,
    decide: Decide | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    await asyncio.to_thread(out_dir.mkdir, parents=True, exist_ok=True)
    results = out_dir / "results.jsonl"
    errors = out_dir / "errors.jsonl"
    done = {(r["suite"], r["case"], r["rep"]) for r in read_jsonl(results)}  # resume
    for rep in range(1, reps + 1):
        for s in cases:
            if (suite, s.id, rep) in done:
                continue
            started = time.monotonic()
            try:
                await reset()
                turns, problems = await run_case(s, start, decide)
            except Exception as e:
                append(
                    errors,
                    {
                        "suite": suite,
                        "case": s.id,
                        "rep": rep,
                        "stage": "agent",
                        "error": f"{type(e).__name__}: {e}",
                    },
                )
                log(f"  {s.id} rep {rep}: ERROR {e}")
                continue
            row: dict[str, Any] = {
                "suite": suite,
                "case": s.id,
                "rep": rep,
                "customer": s.customer,
                "problems": problems,
                "turns": [turn_json(t) for t in turns],
                "seconds": round(time.monotonic() - started, 1),
                "judgements": [],
            }
            if judge is not None:
                try:
                    for i in range(len(turns)):
                        row["judgements"].append((await judge.judge(row, i)).to_json())
                except BudgetExceeded as e:
                    append(
                        errors,
                        {
                            "suite": suite,
                            "case": s.id,
                            "rep": rep,
                            "stage": "judge",
                            "error": str(e),
                        },
                    )
                    log(f"  stopping: {e}")
                    append(results, row)
                    return out_dir
            append(results, row)
            verdicts = [
                "".join(
                    "." if v["verdict"] == "pass" else "x" for v in (j["judgement"] or {}).values()
                )
                for j in row["judgements"]
                if j["judgement"]
            ]
            spent = f" judge ${judge.spent_usd:.2f}" if judge else ""
            log(
                f"  {s.id:30} rep {rep}  rules {'PASS' if not problems else 'FAIL'}  "
                f"judge {' '.join(verdicts) or '-'}{spent}"
            )
    return out_dir


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append(path: Path, row: dict[str, Any]) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, default=str, ensure_ascii=False) + "\n")
