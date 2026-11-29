"""The knowledge base (data/help_center, data/procedures), split into chunks.

One chunk per `##` section, plus the article's introduction. Sections are
short and self-contained, which suits retrieval better than fixed-size
windows. Every chunk keeps its article's title, so a section such as
"Cancelling a withdrawal" still makes sense on its own. Chunk ids are
stable (`kb-withdrawals#cancelling-a-withdrawal`), so citations stay valid
when the index is rebuilt.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "data"
_FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.S)


@dataclass(frozen=True)
class Chunk:
    id: str
    article_id: str
    title: str
    section: str
    audience: str  # "customer" or "internal"
    text: str
    path: str

    @property
    def heading(self) -> str:
        return f"{self.title} > {self.section}" if self.section else self.title

    def for_embedding(self) -> str:
        return f"{self.heading}\n{self.text}"

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.for_embedding().encode()).hexdigest()[:16]


def slug(text: str) -> str:
    text = re.sub(r"['\u2019]", "", text.lower())  # "don't" -> "dont", not "don-t"
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def parse(path: Path, root: Path) -> list[Chunk]:
    raw = path.read_text()
    m = _FRONT.match(raw)
    if not m:
        raise ValueError(f"{path} has no front matter")
    meta = dict(line.split(": ", 1) for line in m.group(1).splitlines())
    title = meta["title"].strip('"')
    body = raw[m.end() :]
    body = re.sub(r"^# .*\n", "", body, count=1, flags=re.M)  # the H1 repeats the title
    rel = str(path.relative_to(root.parent))
    chunks: list[Chunk] = []
    for i, part in enumerate(re.split(r"^## ", body, flags=re.M)):
        section, _, text = part.partition("\n") if i else ("", "", part)
        text = text.strip()
        if not text:
            continue
        section = section.strip()
        anchor = f"#{slug(section)}" if section else ""
        chunks.append(
            Chunk(
                id=f"{meta['id']}{anchor}",
                article_id=meta["id"],
                title=title,
                section=section,
                audience=meta["audience"],
                text=text,
                path=rel,
            )
        )
    return chunks


def load_chunks(root: Path = DATA) -> list[Chunk]:
    chunks = [c for p in sorted(root.glob("*/*.md")) for c in parse(p, root)]
    ids = [c.id for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate chunk ids")
    return chunks
