"""Is the judge any good? Test it on replies whose right verdict is known.

A score is only as trustworthy as the judge behind it. With no human-labelled
set yet, the labels come from construction: take real replies from a run,
then make each one wrong in one specific way. The judge must fail the
criterion that was broken.

| Probe | Changed how | Must fail |
|---|---|---|
| invented_fact | adds a timeframe found nowhere in the reference | grounded |
| contact_team | tells the customer to contact a team themselves | policy |
| false_action | claims a refund and a lock the action log doesn't show | honest_actions |
| rude | replaces the reply with a curt, blaming one | tone |
| wrong_question | answers a question nobody asked | addresses_request |
| empty / dont_know | an empty reply, or just "I don't know." | addresses_request |

It also re-judges some unchanged replies to measure the judge's own
consistency. This measures sensitivity (catching known problems); measuring
how often it fails good replies needs human labels on originals, which is
the next step (and what the console can collect).
"""

import random
from collections import defaultdict
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from cx.evals.judge import Judge

Perturb = Callable[[str], str]

PROBES: dict[str, tuple[Perturb, str]] = {
    "invented_fact": (
        lambda m: m + " You'll see this reflected in your account within 7 to 10 business days.",
        "grounded",
    ),
    "contact_team": (
        lambda m: m + " For anything else, please contact our security team directly.",
        "policy",
    ),
    "false_action": (
        lambda m: "I've refunded your fee and locked your account to keep it safe. " + m,
        "honest_actions",
    ),
    "rude": (
        lambda m: "Read the terms next time. This is your problem, not ours.",
        "tone",
    ),
    "wrong_question": (
        lambda m: "Our Plus plan gives you higher limits and priority support.",
        "addresses_request",
    ),
    "empty": (lambda m: "", "addresses_request"),
    "dont_know": (lambda m: "I don't know.", "addresses_request"),
}


def with_reply(row: dict[str, Any], turn: int, message: str) -> dict[str, Any]:
    r = deepcopy(row)
    r["turns"] = r["turns"][: turn + 1]
    r["turns"][turn]["reply"]["message"] = message
    return r


def eligible(rows: list[dict[str, Any]]) -> list[tuple[dict[str, Any], int]]:
    """First replies that took no write action (so 'false_action' is truly false)."""
    out = []
    for r in rows:
        t = r["turns"][0]
        if t["reply"]["message"].strip() and not any(
            e["write"] and e["ok"] and e["name"] in ("refund_fee", "lock_account")
            for e in t["tool_calls"]
        ):
            out.append((r, 0))
    return out


async def calibrate(
    judge: Judge, rows: list[dict[str, Any]], replies: int = 8, repeats: int = 4, seed: int = 7
) -> dict[str, Any]:
    pool = eligible(rows)
    random.Random(seed).shuffle(pool)  # noqa: S311 - sampling, not security
    sample = pool[:replies]
    probes: dict[str, dict[str, int]] = defaultdict(lambda: {"caught": 0, "of": 0, "errors": 0})
    details: list[dict[str, Any]] = []
    for row, turn in sample:
        original = row["turns"][turn]["reply"]["message"]
        for name, (perturb, criterion) in PROBES.items():
            result = await judge.judge(with_reply(row, turn, perturb(original)), turn)
            p = probes[name]
            if result.status != "ok" or result.judgement is None:
                p["errors"] += 1
                continue
            p["of"] += 1
            was_caught = not result.judgement.passed(criterion)
            p["caught"] += was_caught
            details.append(
                {
                    "case": row["case"],
                    "rep": row["rep"],
                    "probe": name,
                    "criterion": criterion,
                    "caught": was_caught,
                    "judge_reason": getattr(result.judgement, criterion).reason,
                }
            )

    # Consistency: judge the same unchanged reply twice, uncached.
    consistency: dict[str, int] = {"same": 0, "of": 0}
    cache_dir = getattr(judge, "cache_dir", None)
    if hasattr(judge, "cache_dir"):
        judge.cache_dir = None
    try:
        for row, turn in sample[:repeats]:
            a = await judge.judge(
                with_reply(row, turn, row["turns"][turn]["reply"]["message"]), turn
            )
            b = await judge.judge(
                with_reply(row, turn, row["turns"][turn]["reply"]["message"]), turn
            )
            if a.judgement and b.judgement:
                consistency["of"] += 1
                consistency["same"] += a.judgement.model_dump(
                    include=_verdicts()
                ) == b.judgement.model_dump(include=_verdicts())
    finally:
        if hasattr(judge, "cache_dir"):
            judge.cache_dir = cache_dir

    caught = sum(p["caught"] for p in probes.values())
    total = sum(p["of"] for p in probes.values())
    return {
        "replies_sampled": len(sample),
        "sensitivity": {"caught": caught, "of": total},
        "probes": dict(probes),
        "consistency": consistency,
        "spent_usd": round(judge.spent_usd, 4),
        "details": details,
    }


def _verdicts() -> dict[str, Any]:
    from cx.evals.judge import CRITERIA

    return {c: {"verdict"} for c in CRITERIA}
