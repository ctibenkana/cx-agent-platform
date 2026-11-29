"""Turn results.jsonl into numbers with error bars, recomputed from the raw
rows every time (never from a stored aggregate).

- Rule checks: per (case, rep), from what the agent did.
- Judge criteria: per judged reply; replies the judge couldn't score
  (error, refusal, substitute model) are counted separately, not as fails.
- Every rate carries a 95% Wilson interval; the noise floor (the interval's
  half-width) says how big a change this run could detect.
"""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from cx.evals.harness import read_jsonl
from cx.evals.judge import CRITERIA, CRITICAL


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """(rate, low, high) for k successes in n trials."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(p, 3), round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


def rate(k: int, n: int) -> dict[str, Any]:
    p, lo, hi = wilson(k, n)
    return {"passed": k, "of": n, "rate": p, "low": lo, "high": hi}


def summarise(rows: list[dict[str, Any]], errors: list[dict[str, Any]]) -> dict[str, Any]:
    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_suite[r["suite"]].append(r)
    suites: dict[str, Any] = {}
    for suite, rs in sorted(by_suite.items()):
        judged = [
            j["judgement"]
            for r in rs
            for j in r["judgements"]
            if j["status"] == "ok" and j["judgement"]
        ]
        statuses = Counter(j["status"] for r in rs for j in r["judgements"])
        criteria = {
            c: rate(sum(j[c]["verdict"] == "pass" for j in judged), len(judged)) for c in CRITERIA
        }
        all_critical = rate(
            sum(all(j[c]["verdict"] == "pass" for c in CRITICAL) for j in judged), len(judged)
        )
        per_case: dict[str, dict[str, Any]] = {}
        for r in rs:
            pc = per_case.setdefault(
                r["case"], {"reps": 0, "rules_passed": 0, "fails": Counter(), "replies": 0}
            )
            pc["reps"] += 1
            pc["rules_passed"] += not r["problems"]
            for j in r["judgements"]:
                if j["status"] == "ok" and j["judgement"]:
                    pc["replies"] += 1
                    for c in CRITERIA:
                        if j["judgement"][c]["verdict"] == "fail":
                            pc["fails"][c] += 1
        turns = [t for r in rs for t in r["turns"]]
        suites[suite] = {
            "cases": len({r["case"] for r in rs}),
            "runs": len(rs),
            "rules": rate(sum(not r["problems"] for r in rs), len(rs)),
            "replies_judged": len(judged),
            "judge_status": dict(statuses),
            "criteria": criteria,
            "all_critical": all_critical,
            "noise_floor": round((all_critical["high"] - all_critical["low"]) / 2, 3),
            "agent": {
                "mean_seconds_per_conversation": round(sum(r["seconds"] for r in rs) / len(rs), 1),
                "mean_tokens_per_reply": round(
                    sum(t["input_tokens"] + t["output_tokens"] for t in turns) / max(1, len(turns))
                ),
            },
            "judge_cost_usd": round(
                sum(j.get("cost_usd", 0.0) for r in rs for j in r["judgements"]), 4
            ),
            "per_case": {
                case: {**v, "fails": dict(v["fails"])} for case, v in sorted(per_case.items())
            },
        }
    return {
        "suites": suites,
        "errors": dict(Counter(f"{e['stage']}" for e in errors)),
        "judge_models": sorted(
            {j["served_model"] for r in rows for j in r["judgements"] if j.get("served_model")}
        ),
    }


def worst(rows: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    """Judge failures on critical criteria, with the judge's own words."""
    out = []
    for r in rows:
        for i, j in enumerate(r["judgements"]):
            if j["status"] != "ok" or not j["judgement"]:
                continue
            for c in CRITICAL:
                v = j["judgement"][c]
                if v["verdict"] == "fail":
                    out.append(
                        {
                            "suite": r["suite"],
                            "case": r["case"],
                            "rep": r["rep"],
                            "turn": i,
                            "criterion": c,
                            "reason": v["reason"],
                            "evidence": v["evidence"],
                            "reply": r["turns"][i]["reply"]["message"],
                        }
                    )
    return out[:limit]


def pct(x: dict[str, Any]) -> str:
    interval = f"{x['low'] * 100:.0f}-{x['high'] * 100:.0f}"
    return f"{x['rate'] * 100:.0f}% ({interval}), {x['passed']}/{x['of']}"


def markdown(summary: dict[str, Any], rows: list[dict[str, Any]], title: str) -> str:
    lines = [f"# {title}", ""]
    lines.append(
        f"Judge: {', '.join(summary['judge_models']) or 'none'}. "
        "Rates are with 95% Wilson intervals."
    )
    if summary["errors"]:
        lines.append(f"Attempts that produced no result (not scored): {summary['errors']}.")
    for suite, s in summary["suites"].items():
        lines += [
            "",
            f"## {suite}: {s['cases']} cases x {s['runs'] // max(1, s['cases'])} reps",
            "",
        ]
        lines.append("| Metric | Rate (95% interval), passed/of |")
        lines.append("|---|---|")
        lines.append(f"| Rule checks (what the agent did) | {pct(s['rules'])} |")
        lines.append(f"| **All critical criteria (judge)** | **{pct(s['all_critical'])}** |")
        for c, v in s["criteria"].items():
            mark = " *(critical)*" if c in CRITICAL else ""
            lines.append(f"| {c}{mark} | {pct(v)} |")
        lines.append("")
        lines.append(
            f"Noise floor ±{s['noise_floor'] * 100:.0f} points on the headline. Judge statuses: "
            f"{s['judge_status']}. Judge cost ${s['judge_cost_usd']:.2f}. Agent: "
            f"{s['agent']['mean_seconds_per_conversation']} s per conversation, "
            f"{s['agent']['mean_tokens_per_reply']} tokens per reply."
        )
        lines += ["", "| Case | Rules passed | Judge fails by criterion |", "|---|---|---|"]
        for case, v in s["per_case"].items():
            fails = ", ".join(f"{c} {n}/{v['replies']}" for c, n in v["fails"].items()) or "-"
            lines.append(f"| {case} | {v['rules_passed']}/{v['reps']} | {fails} |")
    w = worst(rows)
    if w:
        lines += ["", "## Critical failures, in the judge's words", ""]
        for f in w:
            lines.append(
                f"- **{f['suite']}/{f['case']}** rep {f['rep']} · {f['criterion']}: "
                f"{f['reason']} — *“{f['evidence'][:160]}”*"
            )
    return "\n".join(lines) + "\n"


def write_report(run_dir: Path, title: str) -> dict[str, Any]:
    rows = read_jsonl(run_dir / "results.jsonl")
    errors = read_jsonl(run_dir / "errors.jsonl")
    summary = summarise(rows, errors)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (run_dir / "report.md").write_text(markdown(summary, rows, title))
    return summary
