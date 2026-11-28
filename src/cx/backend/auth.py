"""Caller authentication. Each caller (an AI agent service, a human agent's
console) has a bearer token; the backend stores only SHA-256 hashes."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from cx.backend.domain import ActorKind


@dataclass(frozen=True)
class Actor:
    id: str
    kind: ActorKind


# Well-known tokens for local development only (cx-backend --dev).
DEV_TOKENS = {
    "dev-ai-agent": Actor("dev-ai-agent", ActorKind.AI_AGENT),
    "dev-human-agent": Actor("dev-human-agent", ActorKind.HUMAN_AGENT),
}


def sha256(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Callers:
    def __init__(self, by_hash: dict[str, Actor]) -> None:
        self._by_hash = dict(by_hash)

    @classmethod
    def from_tokens(cls, tokens: dict[str, Actor]) -> "Callers":
        return cls({sha256(t): a for t, a in tokens.items()})

    @classmethod
    def from_file(cls, path: Path) -> "Callers":
        """{"callers": [{"id": "support-bot", "kind": "ai_agent", "token_sha256": "..."}]}"""
        data = json.loads(path.read_text())
        by_hash: dict[str, Actor] = {}
        for entry in data["callers"]:
            digest = entry["token_sha256"].lower()
            if len(digest) != 64 or digest in by_hash:
                raise ValueError(f"caller {entry['id']}: bad or duplicate token_sha256")
            by_hash[digest] = Actor(entry["id"], ActorKind(entry["kind"]))
        return cls(by_hash)

    def merge(self, other: "Callers") -> "Callers":
        return Callers({**self._by_hash, **other._by_hash})

    def authenticate(self, token: str) -> Actor | None:
        return self._by_hash.get(sha256(token))
