"""Summaries of the recorded runs in docs/agent-runs and docs/rag-runs, for
the Results and Replay views. Older runs (steps 3 and 4) lack some fields
(route, rejected); everything here tolerates that."""

import json
import re
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
AGENT_RUNS = REPO / "docs" / "agent-runs"
RAG_RUNS = REPO / "docs" / "rag-runs"

# File name -> (step, label), so the list reads as the project's history.
_LABELS = [
    (r"qwen3-4b-instruct-v(\d)", 3, "Single agent v{0}"),
    (r"step4-([A-F])-(.+)", 4, "Setup {0}: {1}"),
    (r"step5-(single|team)-run(\d)", 5, "{0}, run {1}"),
]


def label_of(name: str) -> tuple[int, str]:
    for pattern, step, fmt in _LABELS:
        m = re.fullmatch(pattern, name)
        if m:
            parts = [g.replace("-", " ") for g in m.groups()]
            if step == 5:
                parts[0] = "Team" if parts[0] == "team" else "Single agent"
            return step, fmt.format(*parts)
    return 0, name


def citation_only(problems: list[str]) -> bool:
    return bool(problems) and all(p.startswith("didn't cite") for p in problems)


def summary(path: Path) -> dict[str, Any]:
    record = json.loads(path.read_text())
    results = record["results"]
    n = len(results) or 1
    step, label = label_of(path.stem)
    turns = [t for r in results for t in r["turns"]]
    return {
        "name": path.stem,
        "step": step,
        "label": label,
        "model": record.get("model"),
        "team": bool(record.get("team")),
        "knowledge": bool(record.get("knowledge")),
        "prompt": record.get("prompt", "procedures"),
        "auto_retrieve": record.get("auto_retrieve", 0),
        "scenarios": len(results),
        "passed": sum(not r["problems"] for r in results),
        "passed_ignoring_citations": sum(
            not r["problems"] or citation_only(r["problems"]) for r in results
        ),
        "mean_seconds": round(sum(t["seconds"] for t in turns) / n, 1),
        "mean_tokens": round(sum(t["input_tokens"] + t["output_tokens"] for t in turns) / n),
        "held_back": sum(len(t.get("rejected", [])) for t in turns),
        "results": [
            {
                "scenario": r["scenario"],
                "customer": r["customer"],
                "problems": r["problems"],
                "status": "pass"
                if not r["problems"]
                else ("citation" if citation_only(r["problems"]) else "fail"),
            }
            for r in results
        ],
    }


def all_runs(directory: Path = AGENT_RUNS) -> list[dict[str, Any]]:
    runs = [summary(p) for p in sorted(directory.glob("*.json"))]
    return sorted(runs, key=lambda r: (r["step"], r["name"]))


def replay(name: str, scenario: str, directory: Path = AGENT_RUNS) -> dict[str, Any] | None:
    path = directory / f"{name}.json"
    if not re.fullmatch(r"[\w.-]+", name) or not path.is_file():
        return None
    for r in json.loads(path.read_text())["results"]:
        if r["scenario"] == scenario:
            return {"run": name, "label": label_of(name)[1], **r}
    return None


def retrieval(directory: Path = RAG_RUNS) -> dict[str, Any] | None:
    path = directory / "retrieval.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    return {
        "embedder": record.get("embedder"),
        "cases": record.get("cases"),
        "summary": {
            name: {k: v for k, v in m.items() if k != "misses@3"}
            for name, m in record["summary"].items()
        },
    }
