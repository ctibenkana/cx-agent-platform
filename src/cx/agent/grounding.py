"""Deterministic grounding checks on a reply, before the customer sees it.

They are cheap and certain where they apply. An LLM judge (step 6) covers
what they can't: whether a statement *means* what the sources say.

- Citations: every source the reply cites must have been retrieved in this
  conversation. A made-up or misremembered id is caught.
- Numbers: every number in the reply (amounts, days, percentages) must
  appear somewhere the agent was shown: tool results, retrieved articles,
  its instructions, or the customer's own messages. "24-48 hours" with no
  source is caught; "2.50 EUR" from the transaction is fine, however it's
  formatted (2.5, 2.50, €2.50, 1,200.00 = 1200).
"""

import re
from collections.abc import Iterable
from decimal import Decimal

# Not part of an id or address (txn_000033, bc1q..., 0x7a3f): no letter, digit or
# underscore just before, and not followed by letters *and more digits*. A unit
# right after is fine ("48h" is still checked).
_NUMBER = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?!\w*\d)")


# "1. Withdraw..." / "2) Then..." at the start of a line: list numbering, not a claim.
_LIST_MARKER = re.compile(r"^\s*\d{1,2}[.)]\s", re.M)


# "2026-10-29T12:00:00Z": split the date from the time, or the id rule above
# would skip the "29" (followed by "T12") and a reply quoting the date would
# look invented. Found in a step 5 run.
_ISO_TIME = re.compile(r"(\d{4}-\d{2}-\d{2})T(?=\d{2}:)")


def numbers(text: str) -> dict[Decimal, str]:
    """Numbers in the text, normalised (35 == 35.00), mapped to how they appeared."""
    text = _ISO_TIME.sub(r"\1 ", text)
    text = _LIST_MARKER.sub(" ", text)
    found: dict[Decimal, str] = {}
    for m in _NUMBER.finditer(text):
        whole, frac = m.group(1).replace(",", ""), m.group(2)
        value = Decimal(f"{whole}.{frac}" if frac else whole).normalize()
        found.setdefault(value, m.group(0))
    return found


def ungrounded_numbers(message: str, shown: Iterable[str]) -> list[str]:
    known: set[Decimal] = set()
    for text in shown:
        known |= numbers(text).keys()
    return [raw for value, raw in numbers(message).items() if value not in known]


def unknown_citations(cited: Iterable[str], retrieved: Iterable[str]) -> list[str]:
    have = set(retrieved)
    return [c for c in cited if c not in have]
