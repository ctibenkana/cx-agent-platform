"""Domain vocabulary of Acme Wallet, a fictional fintech (fiat wallet, debit card, crypto).

Everything in this project is synthetic: the company, its customers and its
policies. No real company's systems or data are modelled.
"""

from decimal import Decimal
from enum import StrEnum


class KycStatus(StrEnum):
    UNVERIFIED = "unverified"
    PENDING = "pending"
    VERIFIED = "verified"
    REJECTED = "rejected"


class AccountStatus(StrEnum):
    ACTIVE = "active"
    LOCKED = "locked"
    CLOSED = "closed"


class Tier(StrEnum):
    STANDARD = "standard"
    PLUS = "plus"


class TxnType(StrEnum):
    DEPOSIT = "deposit"
    BANK_WITHDRAWAL = "bank_withdrawal"
    CARD_PURCHASE = "card_purchase"
    CRYPTO_BUY = "crypto_buy"
    CRYPTO_SELL = "crypto_sell"
    CRYPTO_SEND = "crypto_send"
    CRYPTO_RECEIVE = "crypto_receive"
    SUPPORT_CREDIT = "support_credit"


class TxnStatus(StrEnum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    REVERSED = "reversed"
    CANCELLED = "cancelled"
    ON_HOLD = "on_hold"  # compliance review; the reason is internal


class TicketStatus(StrEnum):
    OPEN = "open"
    ESCALATED = "escalated"
    RESOLVED = "resolved"


class Queue(StrEnum):
    """Human teams a ticket can be escalated to."""

    GENERAL = "general"
    SECURITY = "security"
    COMPLIANCE = "compliance"
    DISPUTES = "disputes"
    PRIVACY = "privacy"


class ApprovalAction(StrEnum):
    FEE_REFUND = "fee_refund"
    GOODWILL_CREDIT = "goodwill_credit"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    USED = "used"


class ActorKind(StrEnum):
    """Who is calling the support API."""

    AI_AGENT = "ai_agent"
    HUMAN_AGENT = "human_agent"


class AuthorKind(StrEnum):
    """Who wrote a ticket message."""

    CUSTOMER = "customer"
    AI_AGENT = "ai_agent"
    HUMAN_AGENT = "human_agent"


# Number of decimal places stored for each currency (amounts are kept as
# integers in minor units, never floats). ETH is simplified to 8 places.
CURRENCY_EXPONENT = {"USD": 2, "EUR": 2, "GBP": 2, "BTC": 8, "ETH": 8}
FIAT = frozenset({"USD", "EUR", "GBP"})


def to_minor(amount: Decimal, currency: str) -> int:
    """Convert a decimal amount to integer minor units, refusing extra precision."""
    exp = CURRENCY_EXPONENT[currency]
    scaled = amount.scaleb(exp)
    if scaled != scaled.to_integral_value():
        raise ValueError(f"{currency} amounts have at most {exp} decimal places")
    return int(scaled)


def format_minor(minor: int, currency: str) -> str:
    """Format integer minor units as a fixed-point string, e.g. 250 USD -> "2.50"."""
    exp = CURRENCY_EXPONENT[currency]
    return f"{Decimal(minor).scaleb(-exp):.{exp}f}"
