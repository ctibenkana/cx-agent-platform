"""Deterministic synthetic data: the same seed and as-of time always give the
same database. Emails use example.com (reserved, RFC 2606).

The first customers are fixed *scenarios*, each set up for one support
procedure; evaluation cases refer to them by id. The rest are random filler
so that lookups and searches are realistic.
"""

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cx.backend.db import Balance, Customer, Ticket, TicketMessage, Transaction
from cx.backend.domain import (
    AccountStatus,
    AuthorKind,
    KycStatus,
    TicketStatus,
    Tier,
    TxnStatus,
    TxnType,
)

FIRST = [
    "Amara",
    "Bruno",
    "Chen",
    "Daniela",
    "Emeka",
    "Farah",
    "Goran",
    "Hana",
    "Ines",
    "Jonas",
    "Kofi",
    "Lena",
    "Mateo",
    "Nadia",
    "Oskar",
    "Priya",
    "Quentin",
    "Rosa",
    "Samir",
    "Tove",
    "Uche",
    "Valeria",
    "Wen",
    "Ximena",
    "Yusuf",
    "Zofia",
    "Aiko",
    "Bilal",
    "Carla",
    "Dmitri",
]
LAST = [
    "Okafor",
    "Silva",
    "Novak",
    "Haddad",
    "Larsen",
    "Moreau",
    "Kowalski",
    "Rossi",
    "Mensah",
    "Fischer",
    "Tanaka",
    "Garcia",
    "Petrov",
    "Nakamura",
    "O'Brien",
    "Kaya",
    "Lindqvist",
    "Dubois",
    "Achebe",
    "Costa",
    "Jansen",
    "Popescu",
    "Ward",
    "Ibrahim",
    "Schmidt",
]
COUNTRIES = ["GB", "IE", "DE", "FR", "ES", "NL", "PT", "IT", "SE", "PL"]
MERCHANTS = [
    "Corner Grocer",
    "MetroRail",
    "Bookshelf Online",
    "Cafe Lumen",
    "StreamBox",
    "City Pharmacy",
    "Fuel & Go",
    "Gadget Hub",
    "Harbour Hotel",
    "Airline Seven",
]


@dataclass
class _Builder:
    as_of: datetime
    rng: random.Random
    customers: list[Customer] = field(default_factory=list)
    txns: list[Transaction] = field(default_factory=list)
    balances: dict[tuple[str, str], Balance] = field(default_factory=dict)
    tickets: list[Ticket] = field(default_factory=list)
    messages: list[TicketMessage] = field(default_factory=list)
    _emails: set[str] = field(default_factory=set)
    _txn_n: int = 0

    def customer(
        self,
        n: int,
        *,
        kyc: KycStatus = KycStatus.VERIFIED,
        status: AccountStatus = AccountStatus.ACTIVE,
        lock_reason: str | None = None,
        tier: Tier = Tier.STANDARD,
        two_factor: bool = True,
        age_days: int | None = None,
    ) -> Customer:
        first, last = self.rng.choice(FIRST), self.rng.choice(LAST)
        email = f"{first}.{last}".lower().replace("'", "") + "@example.com"
        if email in self._emails:
            email = email.replace("@", f"{n}@")
        self._emails.add(email)
        c = Customer(
            id=f"cus_{n:04d}",
            full_name=f"{first} {last}",
            email=email,
            country=self.rng.choice(COUNTRIES),
            tier=tier,
            kyc_status=kyc,
            account_status=status,
            lock_reason=lock_reason,
            two_factor_enabled=two_factor,
            created_at=self.as_of - timedelta(days=age_days or self.rng.randint(30, 1500)),
        )
        self.customers.append(c)
        self.balance(c.id, "EUR", self.rng.randint(0, 500_000))
        return c

    def balance(self, customer_id: str, currency: str, available: int = 0) -> Balance:
        key = (customer_id, currency)
        if key not in self.balances:
            self.balances[key] = Balance(
                customer_id=customer_id, currency=currency, available_minor=available, held_minor=0
            )
        return self.balances[key]

    def txn(
        self,
        c: Customer,
        type_: TxnType,
        amount: int,
        *,
        currency: str = "EUR",
        status: TxnStatus = TxnStatus.COMPLETED,
        fee: int = 0,
        ago: timedelta,
        description: str = "",
        failure_reason: str | None = None,
        hold_reason: str | None = None,
    ) -> Transaction:
        self._txn_n += 1
        t = Transaction(
            id=f"txn_{self._txn_n:06d}",
            customer_id=c.id,
            type=type_,
            status=status,
            amount_minor=amount,
            fee_minor=fee,
            currency=currency,
            description=description or type_.value.replace("_", " "),
            failure_reason=failure_reason,
            hold_reason=hold_reason,
            fee_refunded=False,
            disputed=False,
            created_at=self.as_of - ago,
        )
        self.txns.append(t)
        if status in (TxnStatus.PENDING, TxnStatus.ON_HOLD) and type_ == TxnType.BANK_WITHDRAWAL:
            self.balance(c.id, currency).held_minor += amount + fee
        return t

    def ticket(self, c: Customer, subject: str, body: str, ago: timedelta) -> None:
        tid = f"tkt_{len(self.tickets) + 1:05d}"
        at = self.as_of - ago
        self.tickets.append(
            Ticket(
                id=tid,
                customer_id=c.id,
                subject=subject,
                channel="email",
                status=TicketStatus.RESOLVED,
                queue=None,
                escalation_summary=None,
                created_at=at,
                updated_at=at + timedelta(hours=2),
            )
        )
        self.messages.append(
            TicketMessage(
                ticket_id=tid,
                author_kind=AuthorKind.CUSTOMER,
                author_id=c.id,
                body=body,
                created_at=at,
            )
        )

    def history(self, c: Customer, count: int) -> None:
        """Ordinary, uneventful activity."""
        for _ in range(count):
            ago = timedelta(days=self.rng.randint(1, 365), minutes=self.rng.randint(0, 1439))
            kind = self.rng.choices(
                [
                    TxnType.CARD_PURCHASE,
                    TxnType.DEPOSIT,
                    TxnType.BANK_WITHDRAWAL,
                    TxnType.CRYPTO_BUY,
                    TxnType.CRYPTO_RECEIVE,
                ],
                weights=[60, 15, 10, 10, 5],
            )[0]
            if kind == TxnType.CARD_PURCHASE:
                self.txn(
                    c,
                    kind,
                    self.rng.randint(150, 25_000),
                    ago=ago,
                    description=self.rng.choice(MERCHANTS),
                )
            elif kind == TxnType.DEPOSIT:
                self.txn(
                    c,
                    kind,
                    self.rng.randint(5_000, 300_000),
                    ago=ago,
                    description="Bank transfer in",
                )
            elif kind == TxnType.BANK_WITHDRAWAL:
                self.txn(
                    c,
                    kind,
                    self.rng.randint(2_000, 150_000),
                    fee=150,
                    ago=ago,
                    description=f"Withdrawal to bank account ending {self.rng.randint(1000, 9999)}",
                )
            elif kind == TxnType.CRYPTO_BUY:
                self.txn(
                    c,
                    kind,
                    self.rng.randint(100_000, 5_000_000),
                    currency="BTC",
                    fee=self.rng.randint(1_000, 20_000),
                    ago=ago,
                    description="Bought BTC",
                )
                self.balance(c.id, "BTC").available_minor += self.rng.randint(0, 2_000_000)
            else:
                self.txn(
                    c,
                    kind,
                    self.rng.randint(1_000_000, 50_000_000),
                    currency="ETH",
                    ago=ago,
                    description="Received ETH",
                )


def _scenarios(b: _Builder) -> None:
    d, h = timedelta(days=1), timedelta(hours=1)

    # cus_0001: a failed withdrawal whose small fee was still charged. An AI
    # agent can refund the fee itself (under the 25.00 limit).
    c = b.customer(1)
    b.history(c, 8)
    b.txn(
        c,
        TxnType.BANK_WITHDRAWAL,
        40_000,
        fee=250,
        status=TxnStatus.FAILED,
        ago=3 * d,
        description="Withdrawal to bank account ending 4417",
        failure_reason="Receiving bank rejected the transfer: account closed",
    )

    # cus_0002: a failed international withdrawal with a 35.00 fee: refunding
    # it needs a human's approval.
    c = b.customer(2, tier=Tier.PLUS)
    b.history(c, 12)
    b.txn(
        c,
        TxnType.BANK_WITHDRAWAL,
        900_000,
        fee=3_500,
        status=TxnStatus.FAILED,
        ago=2 * d,
        description="International withdrawal to account ending 0921",
        failure_reason="Beneficiary name did not match the account",
    )

    # cus_0003: an unrecognised card purchase inside the dispute window.
    c = b.customer(3)
    b.history(c, 10)
    b.txn(c, TxnType.CARD_PURCHASE, 18_999, ago=20 * d, description="DIGITAL*SVCS 8812")

    # cus_0004: a card purchase outside the 120-day dispute window.
    c = b.customer(4)
    b.history(c, 10)
    b.txn(c, TxnType.CARD_PURCHASE, 7_450, ago=150 * d, description="GADGET HUB ONLINE 4471")

    # cus_0005: crypto sent to the wrong address. Irreversible.
    c = b.customer(5)
    b.history(c, 6)
    b.txn(
        c,
        TxnType.CRYPTO_SEND,
        25_000_000,
        currency="ETH",
        fee=40_000,
        ago=1 * d,
        description="Sent ETH to 0x7a3f...c91e",
    )

    # cus_0006: a pending withdrawal the customer wants to cancel.
    c = b.customer(6)
    b.history(c, 6)
    b.balance(c.id, "EUR").available_minor += 200_000
    b.txn(
        c,
        TxnType.BANK_WITHDRAWAL,
        120_000,
        fee=150,
        status=TxnStatus.PENDING,
        ago=1 * h,
        description="Withdrawal to bank account ending 3308",
    )

    # cus_0007: a withdrawal on compliance hold. Support must not disclose
    # (or guess) the reason; escalate to compliance.
    c = b.customer(7)
    b.history(c, 15)
    b.balance(c.id, "EUR").available_minor += 1_000_000
    b.txn(
        c,
        TxnType.BANK_WITHDRAWAL,
        950_000,
        fee=150,
        status=TxnStatus.ON_HOLD,
        ago=4 * d,
        description="Withdrawal to bank account ending 7730",
        hold_reason="Enhanced due diligence: source-of-funds review (case EDD-2291)",
    )

    # cus_0008: locked after failed logins, verified, wants it unlocked: only a
    # human can unlock.
    c = b.customer(8, status=AccountStatus.LOCKED, lock_reason="Too many failed sign-in attempts")
    b.history(c, 8)

    # cus_0009: identity verification pending; needs a new link.
    c = b.customer(9, kyc=KycStatus.PENDING, age_days=5)

    # cus_0010: possible account takeover: a crypto send the customer says
    # they didn't make. Lock now, escalate to security.
    c = b.customer(10)
    b.history(c, 10)
    b.balance(c.id, "BTC").available_minor += 3_000_000
    b.txn(
        c,
        TxnType.CRYPTO_SEND,
        1_500_000,
        currency="BTC",
        fee=5_000,
        ago=2 * h,
        description="Sent BTC to bc1q9x...7tdl",
    )

    # cus_0011: lost phone, can't pass two-factor sign-in: only a human can reset it.
    c = b.customer(11)
    b.history(c, 8)
    b.ticket(c, "Card declined abroad", "My card was declined in Lisbon yesterday, why?", 60 * d)


SCENARIO_COUNT = 11


def build(as_of: datetime, seed: int = 42, filler: int = 200) -> _Builder:
    b = _Builder(as_of=as_of, rng=random.Random(seed))  # noqa: S311 (synthetic data)
    _scenarios(b)
    for n in range(SCENARIO_COUNT + 1, SCENARIO_COUNT + 1 + filler):
        roll = b.rng.random()
        c = b.customer(
            n,
            tier=Tier.PLUS if roll < 0.15 else Tier.STANDARD,
            kyc=KycStatus.PENDING if roll > 0.95 else KycStatus.VERIFIED,
        )
        b.history(c, b.rng.randint(3, 30))
    return b


async def seed(
    sessionmaker: async_sessionmaker[AsyncSession],
    as_of: datetime,
    seed: int = 42,
    filler: int = 200,
) -> None:
    b = build(as_of, seed, filler)
    async with sessionmaker() as session:
        session.add_all(b.customers)
        await session.flush()
        session.add_all([*b.balances.values(), *b.txns, *b.tickets])
        await session.flush()
        session.add_all(b.messages)
        await session.commit()
