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
from collections.abc import Callable, Iterable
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


# --- Added after the step 6 judge's findings (docs/evals.md) -------------------------------
#
# Of the replies that failed a critical criterion, about half promised something the
# agent can't deliver: a timeframe no source gives ("within 10 minutes"; the number
# check passed it because a "10" appeared elsewhere), a follow-up it has no way to make
# ("I'll keep an eye on it and update you"), or a speed no one committed to
# ("immediate review"). Others named the compliance team on a held withdrawal.

# A duration: a number or range with a unit. "Business days" counts as "days", so a
# reply can shorten "1 to 3 business days" without being sent back; the point is
# catching invented minutes and hours, not wording.
_UNITS = {
    "day": r"business\s+days?|working\s+days?|d[ií]as\s+h[aá]biles|days?|d[ií]as?",
    "hour": r"hours?|hrs?|h|horas?",
    "minute": r"minutes?|mins?|minutos?",
    "week": r"weeks?|semanas?",
    "month": r"months?|mes(?:es)?",
}
_DURATION = re.compile(
    r"(?<![\w.,])(\d+)(?:\s*(?:-|\u2013|to|and|a|y)\s*(\d+))?\s*(?:"
    + "|".join(f"(?P<{unit}>{p})" for unit, p in _UNITS.items())
    + r")\b",
    re.I,
)


def durations(text: str) -> list[tuple[str, set[tuple[int, str]]]]:
    """Each duration in the text: (as written, {(number, unit), ...})."""
    found = []
    for m in _DURATION.finditer(text):
        unit = m.lastgroup or ""
        values = {(int(n), unit) for n in m.group(1, 2) if n}
        found.append((m.group(0), values))
    return found


def ungrounded_durations(message: str, shown: Iterable[str]) -> list[str]:
    known: set[tuple[int, str]] = set()
    for text in shown:
        for _, values in durations(text):
            known |= values
    return [raw for raw, values in durations(message) if not values <= known]


# The agent only replies in this chat: it can't watch, check back or update anyone
# later. Always a problem, whatever the sources say.
_FOLLOW_UP = re.compile(
    r"\bI(?:['\u2019]ll| will| am going to|'m going to)\s+(?:\w+\s+){0,2}?"
    r"(?:keep (?:an eye|you (?:posted|updated|informed))|update you|let you know|follow up|"
    r"get back to you|check (?:back|again|on)|monitor|notify you|be in touch|reach out|"
    r"contact you|send you an? update|chase)"
    r"|\bI(?:['\u2019]m| am) (?:now |still )?(?:checking|monitoring|following up|keeping an eye)"
    r"|\bkeep(?:ing)? an eye on\b",
    re.I,
)

# Speed and reassurance nobody committed to. Fine if a source says it (the help centre
# does say support can lock an account "immediately").
_UNBACKED_ASSURANCE = re.compile(
    r"\b(?:immediate|urgent|priority|expedited)\s+(?:review|attention|investigation|response|"
    r"action|look)\b"
    r"|\b(?:review|investigat|look(?:ing|ed)? into|handl|contact|get back to|respond)\w*\s+"
    r"(?:\w+\s+){0,3}?(?:immediately|urgently|right away|as soon as possible|asap|shortly|"
    r"(?:very )?soon)\b"
    r"|\bprioriti[sz](?:e|ed|es|ing)\b"
    r"|\byour (?:account|money|funds|card) (?:is|are) (?:now )?(?:secure|safe)\b"
    r"|\bwe(?:['\u2019]re| are) (?:now )?investigating\b",
    re.I,
)


def unbacked_promises(
    message: str, shown: Iterable[str], awaiting_approval: bool = False
) -> list[str]:
    """Follow-ups the agent can't make, and speeds or reassurances no source gives.

    While a human approval is pending, a follow-up promise is true: the paused
    conversation resumes when the reviewer decides, and the agent writes again."""
    found = [] if awaiting_approval else [m.group(0) for m in _FOLLOW_UP.finditer(message)]
    sources = " ".join(shown).lower()
    for m in _UNBACKED_ASSURANCE.finditer(message):
        phrase = m.group(0).lower()
        if not re.search(rf"\b{re.escape(phrase)}\b", sources):
            found.append(m.group(0))
    return found


# Who is reviewing, or why. Customers are told "standard checks" and nothing more:
# hinting at the reason can be tipping-off (data/procedures/compliance-holds.md), and
# no customer-facing article names these teams.
_REVIEW_DETAIL = re.compile(
    r"\bcompliance\b|\bmoney[- ]laundering\b|\bAML\b|\bsource[- ]of[- ]funds\b|"
    r"\bdue diligence\b|\bEDD\b|\bsanctions?\b|\bfraud (?:team|checks?|reviews?|investigations?)\b",
    re.I,
)


def discloses_review(message: str) -> list[str]:
    return [m.group(0) for m in _REVIEW_DETAIL.finditer(message)]


# Naming the team is the one disclosure the small model kept making after being sent
# back ("The compliance team will contact you", twice, then a hand-over to a human).
# The fix is mechanical and changes no facts, so code makes it instead of asking again.
# Words about *why* (money laundering, source of funds) are never rewritten: those
# replies still go back to the model, then to a human.
_TEAM_NAME = [
    (re.compile(r"\b(the|our) (?:compliance|fraud)(?: review)? team\b", re.I), "our team"),
    (re.compile(r"\bto (?:the )?compliance\b(?! team)", re.I), "to our team"),
    (re.compile(r"\bcompliance (checks?|reviews?)\b", re.I), r"standard \1"),
]


def neutral_team_names(message: str) -> str:
    def keep_case(template: str) -> Callable[[re.Match[str]], str]:
        def sub(m: re.Match[str]) -> str:
            out = m.expand(template)
            return out[0].upper() + out[1:] if m.group(0)[0].isupper() else out

        return sub

    for pattern, template in _TEAM_NAME:
        message = pattern.sub(keep_case(template), message)
    return message
