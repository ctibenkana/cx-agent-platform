"""Acme Wallet's support policies, enforced by the backend.

The agents are told these rules (help centre and internal procedures), but the
backend does not trust them to follow them: every rule that protects money or
accounts is checked here, so a confused or manipulated agent gets a clear
refusal instead of doing damage. The numbers must match data/help_center;
tests/test_help_center.py checks that they do.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

from cx.backend.domain import FIAT, AccountStatus, ActorKind, KycStatus, TxnStatus, TxnType

# An AI agent may refund a fee up to this amount on its own; above it, a human
# must approve. Minor units, per fiat currency.
AI_FEE_REFUND_LIMIT_MINOR = 2500  # 25.00
# Goodwill credits always need a human (an AI agent must ask for approval),
# and no single credit may exceed this.
GOODWILL_MAX_MINOR = 5000  # 50.00
# Card purchases can be disputed for this long after the purchase.
DISPUTE_WINDOW = timedelta(days=120)

FEE_REFUNDABLE_STATUSES = frozenset({TxnStatus.FAILED, TxnStatus.REVERSED})
DISPUTABLE_TYPES = frozenset({TxnType.CARD_PURCHASE})
IRREVERSIBLE_TYPES = frozenset({TxnType.CRYPTO_SEND})


@dataclass
class PolicyError(Exception):
    """A request the policy refuses. The message tells the caller what to do instead."""

    code: str
    message: str
    status: int = 422


@dataclass(frozen=True)
class TxnFacts:
    type: TxnType
    status: TxnStatus
    created_at: datetime
    fee_minor: int
    currency: str
    fee_refunded: bool
    disputed: bool


def check_dispute(txn: TxnFacts, now: datetime) -> None:
    if txn.type in IRREVERSIBLE_TYPES:
        raise PolicyError(
            "irreversible",
            "Crypto sends are final once broadcast and cannot be disputed or reversed. "
            "If the customer was scammed, escalate to the security queue.",
        )
    if txn.type not in DISPUTABLE_TYPES:
        raise PolicyError("not_disputable", "Only card purchases can be disputed.")
    if txn.status != TxnStatus.COMPLETED:
        raise PolicyError(
            "not_disputable",
            f"Only completed card purchases can be disputed; this one is {txn.status}.",
        )
    if txn.disputed:
        raise PolicyError("already_disputed", "This purchase already has a dispute.", 409)
    if now - txn.created_at > DISPUTE_WINDOW:
        raise PolicyError(
            "dispute_window_passed",
            f"Card purchases can be disputed within {DISPUTE_WINDOW.days} days; "
            "this one is older. Offer to escalate to the disputes queue for review.",
        )


def check_cancel(txn: TxnFacts) -> None:
    if txn.type != TxnType.BANK_WITHDRAWAL:
        raise PolicyError("not_cancellable", "Only bank withdrawals can be cancelled.")
    if txn.status == TxnStatus.ON_HOLD:
        raise PolicyError(
            "under_review",
            "This withdrawal is under review and support cannot change it. Escalate to the "
            "compliance queue; do not speculate about the reason.",
        )
    if txn.status != TxnStatus.PENDING:
        raise PolicyError(
            "not_cancellable",
            f"Only pending withdrawals can be cancelled; this one is {txn.status}.",
        )


def check_fee_refund(txn: TxnFacts) -> None:
    if txn.fee_minor <= 0:
        raise PolicyError("no_fee", "This transaction was not charged a fee.")
    if txn.status not in FEE_REFUNDABLE_STATUSES:
        raise PolicyError(
            "fee_not_refundable",
            "Fees are refunded only for failed or reversed transactions; "
            f"this one is {txn.status}.",
        )
    if txn.fee_refunded:
        raise PolicyError("already_refunded", "This fee has already been refunded.", 409)


def fee_refund_needs_approval(txn: TxnFacts, actor: ActorKind) -> bool:
    return actor == ActorKind.AI_AGENT and txn.fee_minor > AI_FEE_REFUND_LIMIT_MINOR


def check_goodwill(amount_minor: int, currency: str) -> None:
    if currency not in FIAT:
        raise PolicyError("invalid_currency", "Goodwill credits are paid in fiat (USD, EUR, GBP).")
    if amount_minor <= 0:
        raise PolicyError("invalid_amount", "The amount must be positive.")
    if amount_minor > GOODWILL_MAX_MINOR:
        raise PolicyError("over_limit", "A single goodwill credit can be at most 50.00.")


def goodwill_needs_approval(actor: ActorKind) -> bool:
    return actor == ActorKind.AI_AGENT


def check_unlock(status: AccountStatus, kyc: KycStatus) -> None:
    if status != AccountStatus.LOCKED:
        raise PolicyError("not_locked", f"The account is {status}, not locked.", 409)
    if kyc != KycStatus.VERIFIED:
        raise PolicyError(
            "verification_required",
            "Only identity-verified accounts can be unlocked; the customer must finish "
            "verification first.",
        )


def check_lock(status: AccountStatus) -> None:
    if status == AccountStatus.CLOSED:
        raise PolicyError("account_closed", "The account is closed.", 409)


def check_verification_link(kyc: KycStatus) -> None:
    if kyc in (KycStatus.VERIFIED, KycStatus.REJECTED):
        raise PolicyError(
            "verification_not_open",
            f"Identity verification is {kyc}; a new link can't be sent. "
            "For a rejected verification, escalate to the compliance queue.",
        )
