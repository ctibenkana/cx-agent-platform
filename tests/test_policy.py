from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from cx.backend import policy
from cx.backend.domain import ActorKind, TxnStatus, TxnType, format_minor, to_minor
from cx.backend.policy import PolicyError, TxnFacts

NOW = datetime(2026, 11, 1, tzinfo=UTC)


def txn(**overrides: object) -> TxnFacts:
    base: dict[str, object] = {
        "type": TxnType.CARD_PURCHASE,
        "status": TxnStatus.COMPLETED,
        "created_at": NOW - timedelta(days=10),
        "fee_minor": 0,
        "currency": "EUR",
        "fee_refunded": False,
        "disputed": False,
    }
    return TxnFacts(**{**base, **overrides})  # type: ignore[arg-type]


def refused(fn: object, *args: object) -> str:
    with pytest.raises(PolicyError) as e:
        fn(*args)  # type: ignore[operator]
    return e.value.code


def test_money_round_trips_and_refuses_extra_precision() -> None:
    assert to_minor(Decimal("12.34"), "EUR") == 1234
    assert format_minor(250, "USD") == "2.50"
    assert format_minor(1_500_000, "BTC") == "0.01500000"
    with pytest.raises(ValueError, match="decimal places"):
        to_minor(Decimal("1.234"), "EUR")


def test_dispute_window_is_inclusive_of_day_120() -> None:
    policy.check_dispute(txn(created_at=NOW - timedelta(days=120)), NOW)
    old = txn(created_at=NOW - timedelta(days=120, seconds=1))
    assert refused(policy.check_dispute, old, NOW) == "dispute_window_passed"


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"type": TxnType.CRYPTO_SEND}, "irreversible"),
        ({"type": TxnType.BANK_WITHDRAWAL}, "not_disputable"),
        ({"status": TxnStatus.PENDING}, "not_disputable"),
        ({"disputed": True}, "already_disputed"),
    ],
)
def test_dispute_refusals(overrides: dict[str, object], code: str) -> None:
    assert refused(policy.check_dispute, txn(**overrides), NOW) == code


def test_fee_refunds_only_for_failed_or_reversed_with_a_fee() -> None:
    failed = txn(type=TxnType.BANK_WITHDRAWAL, status=TxnStatus.FAILED, fee_minor=150)
    policy.check_fee_refund(failed)
    policy.check_fee_refund(
        txn(type=TxnType.BANK_WITHDRAWAL, status=TxnStatus.REVERSED, fee_minor=150)
    )
    assert refused(policy.check_fee_refund, txn(fee_minor=150)) == "fee_not_refundable"
    assert refused(policy.check_fee_refund, txn(status=TxnStatus.FAILED)) == "no_fee"
    done = txn(status=TxnStatus.FAILED, fee_minor=150, fee_refunded=True)
    assert refused(policy.check_fee_refund, done) == "already_refunded"


def test_ai_approval_threshold_is_strictly_above_25() -> None:
    at_limit = txn(status=TxnStatus.FAILED, fee_minor=2500)
    over = txn(status=TxnStatus.FAILED, fee_minor=2501)
    assert not policy.fee_refund_needs_approval(at_limit, ActorKind.AI_AGENT)
    assert policy.fee_refund_needs_approval(over, ActorKind.AI_AGENT)
    assert not policy.fee_refund_needs_approval(over, ActorKind.HUMAN_AGENT)


def test_goodwill_limits() -> None:
    policy.check_goodwill(5000, "EUR")
    assert refused(policy.check_goodwill, 5001, "EUR") == "over_limit"
    assert refused(policy.check_goodwill, 100, "BTC") == "invalid_currency"
    assert policy.goodwill_needs_approval(ActorKind.AI_AGENT)
    assert not policy.goodwill_needs_approval(ActorKind.HUMAN_AGENT)


def test_withdrawal_under_review_cannot_be_cancelled() -> None:
    held = txn(type=TxnType.BANK_WITHDRAWAL, status=TxnStatus.ON_HOLD)
    assert refused(policy.check_cancel, held) == "under_review"
    policy.check_cancel(txn(type=TxnType.BANK_WITHDRAWAL, status=TxnStatus.PENDING))
