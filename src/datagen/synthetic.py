"""Deterministic synthetic customers, accounts, transactions and disputes.

Everything derives from one seed and a fixed ``as_of`` date, so two runs produce identical
rows. On top of organic activity the generator plants known scenarios that match common
complaint types; their ground truth is returned in ``SyntheticData.scenarios`` and written to
``eval/scenarios.json`` for the agent eval cases.

Conventions (see docs/adr/0001):
- ``customer_id``: ``CUST-######``. Planted customers are ``CUST-9SSNNN`` (S = scenario).
- ``txn_id``: ``TXN-`` + 10 upper-case hex digits.
- Amounts are positive USD; ``direction`` says debit or credit.
- An organic failed P2P transfer is auto-reversed by a credit row whose ``related_txn_id``
  points to it. A planted ``failed_transfer_not_reversed`` has no such row.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from faker import Faker

AS_OF = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
HISTORY_DAYS = 180

_TXN_MULTIPLIER = 0x9E3779B97F  # odd, so i -> i * m mod 2**40 is a bijection
_TXN_SPACE = 1 << 40

PRODUCT_PROBS = {
    "checking_savings": 0.85,
    "credit_card": 0.60,
    "money_transfer": 0.40,
    "consumer_loan": 0.25,
}
MONTHLY_TXNS = {"checking_savings": 10, "credit_card": 7, "money_transfer": 4}

SCENARIOS = (
    "failed_transfer_not_reversed",
    "duplicate_card_charge",
    "late_fee_dispute",
    "loan_autopay_returned",
)
PER_SCENARIO = 6


@dataclass(slots=True)
class Customer:
    customer_id: str
    full_name: str
    city: str
    state: str
    kyc_tier: str
    created_at: datetime


@dataclass(slots=True)
class Account:
    account_id: str
    customer_id: str
    product: str
    account_last4: str
    status: str
    opened_at: datetime


@dataclass(slots=True)
class Txn:
    txn_id: str
    account_id: str
    ts: datetime
    amount_usd: Decimal
    direction: str
    merchant: str | None
    channel: str
    status: str
    description: str | None
    related_txn_id: str | None = None


@dataclass(slots=True)
class Dispute:
    dispute_id: str
    txn_id: str
    opened_at: datetime
    reason: str
    state: str
    resolved_at: datetime | None


@dataclass
class SyntheticData:
    customers: list[Customer] = field(default_factory=list)
    accounts: list[Account] = field(default_factory=list)
    transactions: list[Txn] = field(default_factory=list)
    disputes: list[Dispute] = field(default_factory=list)
    scenarios: list[dict[str, Any]] = field(default_factory=list)


def txn_id_for(i: int) -> str:
    """Map a counter to a unique, random-looking id (bijective on 40 bits)."""
    return f"TXN-{(i * _TXN_MULTIPLIER) % _TXN_SPACE:010X}"


def _money(rng: random.Random, lo: float, hi: float) -> Decimal:
    return Decimal(f"{rng.uniform(lo, hi):.2f}")


class _Generator:
    def __init__(self, seed: int, as_of: datetime, id_offset: int = 0) -> None:
        self.rng = random.Random(seed)
        self.fake = Faker("en_US")
        self.fake.seed_instance(seed)
        self.as_of = as_of
        self.start = as_of - timedelta(days=HISTORY_DAYS)
        self.data = SyntheticData()
        self._txn_counter = id_offset * 100
        self._account_counter = id_offset
        self._dispute_counter = id_offset // 10
        self.merchants = sorted({self.fake.company() for _ in range(200)})
        self.employers = self.merchants[:40]
        self.billers = [
            "City Power & Light",
            "Metro Water",
            "Skyline Wireless",
            "Northstar Internet",
            "Allied Auto Insurance",
            "Greenway Gas",
        ]

    # ---- id helpers -------------------------------------------------------------------
    def _next_txn_id(self) -> str:
        self._txn_counter += 1
        return txn_id_for(self._txn_counter)

    def _next_account_id(self) -> str:
        self._account_counter += 1
        return f"ACC-{self._account_counter:07d}"

    def _next_dispute_id(self) -> str:
        self._dispute_counter += 1
        return f"DSP-{self._dispute_counter:06d}"

    def _rand_ts(self, after: datetime | None = None, days_back: int | None = None) -> datetime:
        lo = after or self.start
        if days_back is not None:
            lo = max(lo, self.as_of - timedelta(days=days_back))
        span = (self.as_of - lo).total_seconds()
        return lo + timedelta(seconds=int(self.rng.uniform(0, span)))

    def add_txn(self, **kw: Any) -> Txn:
        txn = Txn(txn_id=self._next_txn_id(), **kw)
        self.data.transactions.append(txn)
        return txn

    # ---- entities ---------------------------------------------------------------------
    def make_customer(self, customer_id: str) -> Customer:
        c = Customer(
            customer_id=customer_id,
            full_name=self.fake.name(),
            city=self.fake.city(),
            state=self.fake.state_abbr(include_territories=False),
            kyc_tier="full" if self.rng.random() < 0.8 else "min",
            created_at=self.start - timedelta(days=self.rng.randint(30, 2000)),
        )
        self.data.customers.append(c)
        return c

    def make_account(self, customer: Customer, product: str) -> Account:
        a = Account(
            account_id=self._next_account_id(),
            customer_id=customer.customer_id,
            product=product,
            account_last4=f"{self.rng.randint(0, 9999):04d}",
            status="active" if self.rng.random() < 0.95 else "closed",
            opened_at=customer.created_at + timedelta(days=self.rng.randint(0, 25)),
        )
        self.data.accounts.append(a)
        return a

    # ---- organic activity -------------------------------------------------------------
    def _status(self) -> str:
        r = self.rng.random()
        if r < 0.024:
            return "failed"
        if r < 0.037:
            return "reversed"
        if r < 0.041:
            return "pending"
        return "success"

    def _organic_debit(
        self, acct: Account, channel: str, merchant: str, lo: float, hi: float
    ) -> None:
        status = self._status()
        ts = self._rand_ts(after=acct.opened_at)
        amount = _money(self.rng, lo, hi)
        desc = {"failed": "Declined" if channel != "p2p" else "Transfer failed"}.get(status)
        txn = self.add_txn(
            account_id=acct.account_id,
            ts=ts,
            amount_usd=amount,
            direction="debit",
            merchant=merchant,
            channel=channel,
            status=status,
            description=desc,
        )
        # Organic failed P2P transfers and reversed charges get a crediting row.
        if (status == "failed" and channel == "p2p") or status == "reversed":
            back = ts + timedelta(hours=self.rng.randint(2, 48))
            if back <= self.as_of:
                self.add_txn(
                    account_id=acct.account_id,
                    ts=back,
                    amount_usd=amount,
                    direction="credit",
                    merchant=merchant,
                    channel=channel,
                    status="success",
                    description="Reversal",
                    related_txn_id=txn.txn_id,
                )
        if channel == "card" and status == "success" and self.rng.random() < 0.002:
            opened = ts + timedelta(days=self.rng.randint(1, 20))
            if opened <= self.as_of:
                state = self.rng.choice(["open", "resolved_refund", "resolved_denied"])
                resolved = None if state == "open" else min(opened + timedelta(days=12), self.as_of)
                self.data.disputes.append(
                    Dispute(
                        self._next_dispute_id(),
                        txn.txn_id,
                        opened,
                        self.rng.choice(["not_received", "unauthorized", "wrong_amount"]),
                        state,
                        resolved,
                    )
                )

    def _n_monthly(self, rate: float, acct: Account) -> int:
        months = max((self.as_of - max(acct.opened_at, self.start)).days / 30.0, 0.0)
        mean = rate * months
        return max(0, int(self.rng.gauss(mean, mean**0.5 if mean else 0)))

    def organic(self, acct: Account) -> None:
        rng = self.rng
        p = acct.product
        if p == "checking_savings":
            for _ in range(self._n_monthly(MONTHLY_TXNS[p], acct)):
                channel = rng.choices(
                    ["card", "atm", "ach", "p2p", "online"], [55, 10, 10, 15, 10]
                )[0]
                if channel == "card":
                    self._organic_debit(acct, "card", rng.choice(self.merchants), 3, 250)
                elif channel == "atm":
                    self._organic_debit(acct, "atm", "ATM withdrawal", 20, 400)
                elif channel == "p2p":
                    self._organic_debit(acct, "p2p", f"P2P to {self.fake.first_name()}", 10, 600)
                else:
                    self._organic_debit(acct, channel, rng.choice(self.billers), 30, 300)
            employer = rng.choice(self.employers)
            pay = _money(rng, 900, 3500)
            ts = max(acct.opened_at, self.start) + timedelta(days=rng.randint(0, 13))
            while ts <= self.as_of:
                self.add_txn(
                    account_id=acct.account_id,
                    ts=ts,
                    amount_usd=pay,
                    direction="credit",
                    merchant=f"PAYROLL {employer}",
                    channel="ach",
                    status="success",
                    description="Direct deposit",
                )
                ts += timedelta(days=14)
        elif p == "credit_card":
            for _ in range(self._n_monthly(MONTHLY_TXNS[p], acct)):
                self._organic_debit(acct, "card", rng.choice(self.merchants), 5, 400)
            ts = max(acct.opened_at, self.start) + timedelta(days=rng.randint(0, 29))
            while ts <= self.as_of:
                self.add_txn(
                    account_id=acct.account_id,
                    ts=ts,
                    amount_usd=_money(rng, 50, 1200),
                    direction="credit",
                    merchant=None,
                    channel="ach",
                    status="success",
                    description="PAYMENT THANK YOU",
                )
                ts += timedelta(days=30)
        elif p == "money_transfer":
            for _ in range(self._n_monthly(MONTHLY_TXNS[p], acct)):
                if rng.random() < 0.7:
                    self._organic_debit(acct, "p2p", f"P2P to {self.fake.first_name()}", 5, 500)
                else:
                    self.add_txn(
                        account_id=acct.account_id,
                        ts=self._rand_ts(after=acct.opened_at),
                        amount_usd=_money(rng, 20, 500),
                        direction="credit",
                        merchant=f"P2P from {self.fake.first_name()}",
                        channel="p2p",
                        status="success",
                        description=None,
                    )
        elif p == "consumer_loan":
            emi = _money(rng, 120, 650)
            ts = max(acct.opened_at, self.start) + timedelta(days=rng.randint(0, 29))
            while ts <= self.as_of:
                self.add_txn(
                    account_id=acct.account_id,
                    ts=ts,
                    amount_usd=emi,
                    direction="debit",
                    merchant="Loan autopay",
                    channel="ach",
                    status="success",
                    description="Scheduled loan payment",
                )
                ts += timedelta(days=30)

    # ---- planted scenarios ------------------------------------------------------------
    def _recent(self, max_days: int = 20) -> datetime:
        return self.as_of - timedelta(
            days=self.rng.randint(3, max_days), hours=self.rng.randint(0, 20)
        )

    def plant(
        self, scenario: str, customer: Customer, accounts: dict[str, Account]
    ) -> dict[str, Any]:
        rng = self.rng
        truth: dict[str, Any] = {"scenario": scenario, "customer_id": customer.customer_id}
        if scenario == "failed_transfer_not_reversed":
            acct = accounts.get("money_transfer") or accounts["checking_savings"]
            name = self.fake.first_name()
            t = self.add_txn(
                account_id=acct.account_id,
                ts=self._recent(),
                amount_usd=_money(rng, 60, 900),
                direction="debit",
                merchant=f"P2P to {name}",
                channel="p2p",
                status="failed",
                description="Transfer failed at recipient institution; funds debited",
            )
            truth.update(product=acct.product, txn_ids=[t.txn_id], amount_usd=str(t.amount_usd))
        elif scenario == "duplicate_card_charge":
            acct = accounts["credit_card"]
            merchant = rng.choice(self.merchants)
            amount = _money(rng, 40, 700)
            ts = self._recent()
            first = self.add_txn(
                account_id=acct.account_id,
                ts=ts,
                amount_usd=amount,
                direction="debit",
                merchant=merchant,
                channel="card",
                status="success",
                description=None,
            )
            second = self.add_txn(
                account_id=acct.account_id,
                ts=ts + timedelta(seconds=rng.randint(40, 180)),
                amount_usd=amount,
                direction="debit",
                merchant=merchant,
                channel="card",
                status="success",
                description=None,
            )
            truth.update(
                product="credit_card",
                txn_ids=[first.txn_id, second.txn_id],
                duplicate_txn_id=second.txn_id,
                amount_usd=str(amount),
            )
            if rng.random() < 0.5:
                d = Dispute(
                    self._next_dispute_id(),
                    second.txn_id,
                    second.ts + timedelta(days=1),
                    "duplicate",
                    "open",
                    None,
                )
                self.data.disputes.append(d)
                truth["dispute_id"] = d.dispute_id
        elif scenario == "late_fee_dispute":
            acct = accounts["credit_card"]
            due = self._recent(15)
            payment = self.add_txn(
                account_id=acct.account_id,
                ts=due + timedelta(hours=rng.choice([-6, 3, 20])),
                amount_usd=_money(rng, 80, 600),
                direction="credit",
                merchant=None,
                channel="ach",
                status="success",
                description="PAYMENT THANK YOU",
            )
            fee = self.add_txn(
                account_id=acct.account_id,
                ts=due + timedelta(days=1),
                amount_usd=Decimal("32.00"),
                direction="debit",
                merchant=None,
                channel="fee",
                status="success",
                description="LATE FEE",
            )
            interest = self.add_txn(
                account_id=acct.account_id,
                ts=due + timedelta(days=1, minutes=1),
                amount_usd=_money(rng, 8, 45),
                direction="debit",
                merchant=None,
                channel="fee",
                status="success",
                description="INTEREST CHARGE",
            )
            truth.update(
                product="credit_card",
                txn_ids=[payment.txn_id, fee.txn_id, interest.txn_id],
                fee_txn_id=fee.txn_id,
                amount_usd=str(fee.amount_usd),
                due_date=due.date().isoformat(),
            )
        elif scenario == "loan_autopay_returned":
            acct = accounts["consumer_loan"]
            emi = _money(rng, 150, 600)
            first_try = self._recent(18)
            ids = []
            for k in range(2):
                ts = first_try + timedelta(days=3 * k)
                t1 = self.add_txn(
                    account_id=acct.account_id,
                    ts=ts,
                    amount_usd=emi,
                    direction="debit",
                    merchant="Loan autopay",
                    channel="ach",
                    status="failed",
                    description="AUTOPAY RETURNED - R01 insufficient funds",
                )
                t2 = self.add_txn(
                    account_id=acct.account_id,
                    ts=ts + timedelta(hours=1),
                    amount_usd=Decimal("25.00"),
                    direction="debit",
                    merchant=None,
                    channel="fee",
                    status="success",
                    description="RETURNED PAYMENT FEE",
                )
                ids += [t1.txn_id, t2.txn_id]
            truth.update(product="consumer_loan", txn_ids=ids, amount_usd=str(emi))
        else:  # pragma: no cover - guarded by SCENARIOS
            raise ValueError(scenario)
        return truth


_REQUIRED = {
    "failed_transfer_not_reversed": ("money_transfer",),
    "duplicate_card_charge": ("credit_card",),
    "late_fee_dispute": ("credit_card",),
    "loan_autopay_returned": ("consumer_loan",),
}


# Planted customers use their own random stream and id range, so their ground truth
# (txn ids, amounts) is identical whether the full bank or the small CI fixture is seeded.
_PLANT_SEED_OFFSET = 1_000
_PLANT_ID_OFFSET = 9_000_000


def generate(n_customers: int = 2000, seed: int = 42, as_of: datetime = AS_OF) -> SyntheticData:
    """Generate the synthetic bank. ``n_customers`` excludes the planted customers."""
    g = _Generator(seed, as_of)
    for i in range(1, n_customers + 1):
        cust = g.make_customer(f"CUST-{i:06d}")
        for product, prob in PRODUCT_PROBS.items():
            if g.rng.random() < prob:
                g.organic(g.make_account(cust, product))

    p = _Generator(seed + _PLANT_SEED_OFFSET, as_of, id_offset=_PLANT_ID_OFFSET)
    for s_idx, scenario in enumerate(SCENARIOS, start=1):
        for n in range(1, PER_SCENARIO + 1):
            cust = p.make_customer(f"CUST-9{s_idx:02d}{n:03d}")
            accounts: dict[str, Account] = {}
            for product in ("checking_savings", *_REQUIRED[scenario]):
                if product not in accounts:
                    accounts[product] = p.make_account(cust, product)
                    accounts[product].status = "active"
                    p.organic(accounts[product])
            p.data.scenarios.append(p.plant(scenario, cust, accounts))

    data = g.data
    data.customers += p.data.customers
    data.accounts += p.data.accounts
    data.transactions += p.data.transactions
    data.disputes += p.data.disputes
    data.scenarios = p.data.scenarios
    data.transactions.sort(key=lambda t: (t.account_id, t.ts))
    return data
