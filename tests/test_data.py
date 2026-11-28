"""Synthetic data is deterministic, and the written policies match the enforced ones."""

import re
from pathlib import Path

from conftest import AS_OF

from cx.backend import policy
from cx.backend.domain import format_minor
from cx.backend.seed import SCENARIO_COUNT, build

DATA = Path(__file__).parent.parent / "data"


def snapshot(seed: int) -> list[tuple[object, ...]]:
    b = build(AS_OF, seed, filler=50)
    return [(c.id, c.email, c.kyc_status) for c in b.customers] + [
        (t.id, t.customer_id, t.type, t.amount_minor, t.created_at) for t in b.txns
    ]


def test_same_seed_same_data() -> None:
    assert snapshot(7) == snapshot(7)
    assert snapshot(7) != snapshot(8)


def test_scenarios_come_first_with_stable_ids() -> None:
    b = build(AS_OF, filler=0)
    assert [c.id for c in b.customers] == [f"cus_{n:04d}" for n in range(1, SCENARIO_COUNT + 1)]
    assert len({c.email for c in build(AS_OF, filler=500).customers}) == SCENARIO_COUNT + 500


def front_matter(path: Path) -> dict[str, str]:
    m = re.match(r"---\n(.*?)\n---\n", path.read_text(), re.S)
    assert m, f"{path.name} has no front matter"
    return dict(line.split(": ", 1) for line in m.group(1).splitlines())


def test_articles_have_front_matter() -> None:
    articles = sorted(DATA.glob("*/*.md"))
    assert len(articles) >= 10
    ids = [front_matter(a)["id"] for a in articles]
    assert len(set(ids)) == len(ids)
    for a in articles:
        meta = front_matter(a)
        assert meta["audience"] == ("internal" if a.parent.name == "procedures" else "customer")


def text(name: str) -> str:
    return next(DATA.glob(f"*/{name}.md")).read_text()


def test_written_policy_matches_enforced_policy() -> None:
    assert f"**{policy.DISPUTE_WINDOW.days} days**" in text("card-disputes")
    refunds = text("refunds-and-approvals")
    assert f"**{format_minor(policy.AI_FEE_REFUND_LIMIT_MINOR, 'EUR')}**" in refunds
    assert f"**{format_minor(policy.GOODWILL_MAX_MINOR, 'EUR')}**" in refunds
    assert f"{policy.DISPUTE_WINDOW.days}-day" in text("escalation")
