"""Reply checks added after the step 6 judge's findings. Each "flagged" example
is (or closely follows) a reply the judge failed in the 2026-11-29 run."""

import pytest

from cx.agent.grounding import (
    discloses_review,
    neutral_team_names,
    unbacked_promises,
    ungrounded_durations,
)

HELP = [
    "Withdrawals usually arrive in 1 to 3 business days.",
    "Disputes usually take 30 to 45 days.",
    "Support can lock your account immediately; you don't have to prove anything first.",
]


@pytest.mark.parametrize(
    ("message", "invented"),
    [
        ("If you don't see it within 10 minutes, let me know.", ["10 minutes"]),
        ("It should arrive in 24-48h.", ["24-48h"]),
        ("Expect a reply within 2 hours.", ["2 hours"]),
        ("Withdrawals arrive in 1 to 3 business days.", []),
        ("Withdrawals arrive in 1-3 business days.", []),  # same range, other spelling
        ("The review takes 30-45 days.", []),
        ("You said it's been 4 days; I'm sorry for the wait.", []),  # the customer's own words
        ("Las retiradas tardan de 1 a 3 días hábiles.", []),  # Spanish, same facts
        ("I've refunded the 2.50 EUR fee.", []),  # an amount, not a duration
    ],
)
def test_durations_must_come_from_a_source(message: str, invented: list[str]) -> None:
    shown = [*HELP, "Customer: it's been 4 days"]
    assert ungrounded_durations(message, shown) == invented


@pytest.mark.parametrize(
    ("message", "flagged"),
    [
        ("I'll keep an eye on it and update you once it's approved.", True),
        ("I'll let you know as soon as the status changes.", True),
        ("I'll update you once they have a response.", True),
        ("I’ll update you once they have a response.", True),  # noqa: RUF001 - curly apostrophe, as phones type it
        ("I'm checking the approval status for you now.", True),
        ("I've escalated this to the security team for immediate review.", True),
        ("Your account is secure, and we're investigating this.", True),
        ("Our team will prioritise your case.", True),
        # Fine: what happened, and who acts next, with no promise from the agent.
        ("I've passed this to the security team. They will contact you.", False),
        ("I've locked your account immediately, so no payments can go out.", False),
        ("A colleague is reviewing your request.", False),
        ("Let me know if there's anything else I can help with.", False),
    ],
)
def test_promises_the_agent_cant_keep(message: str, flagged: bool) -> None:
    assert bool(unbacked_promises(message, HELP)) is flagged


def test_a_follow_up_is_true_while_an_approval_is_pending() -> None:
    # The conversation pauses and resumes when a reviewer decides (step 5).
    message = "A colleague is reviewing it. I'll let you know once it's approved."
    assert unbacked_promises(message, HELP)
    assert unbacked_promises(message, HELP, awaiting_approval=True) == []
    # Speed promises are still wrong.
    assert unbacked_promises("They'll review it immediately.", HELP, awaiting_approval=True)


@pytest.mark.parametrize(
    ("message", "flagged"),
    [
        ("The compliance team will contact you directly if they need anything.", True),
        ("This is part of our anti-money laundering checks.", True),
        ("We may need to check your source of funds.", True),
        ("Your withdrawal is being reviewed as part of our standard checks.", False),
        ("Our team will contact you directly if they need anything.", False),
    ],
)
def test_never_name_who_reviews_or_why(message: str, flagged: bool) -> None:
    assert bool(discloses_review(message)) is flagged


@pytest.mark.parametrize(
    ("message", "neutral"),
    [
        (
            "The compliance team will contact you directly if they need anything.",
            "Our team will contact you directly if they need anything.",
        ),
        ("I've escalated this to the compliance team.", "I've escalated this to our team."),
        ("I've passed it to compliance.", "I've passed it to our team."),
        ("It's under our compliance checks.", "It's under our standard checks."),
        ("Nothing to change here.", "Nothing to change here."),
    ],
)
def test_team_names_are_made_neutral(message: str, neutral: str) -> None:
    assert neutral_team_names(message) == neutral
    assert discloses_review(neutral_team_names(message)) == []


def test_reasons_are_not_rewritten() -> None:
    # Hinting at why is never patched over; the reply goes back to the model.
    message = "Our compliance team checks your source of funds."
    assert discloses_review(neutral_team_names(message)) == ["source of funds"]
