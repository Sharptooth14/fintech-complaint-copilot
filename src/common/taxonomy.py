"""Product taxonomy shared by triage, policies, accounts, memory and evals (ADR 0001 §2)."""

from typing import Literal, get_args

Product = Literal[
    "credit_card",
    "checking_savings",
    "money_transfer",
    "consumer_loan",
    "debt_collection",
    "credit_reporting",
]
PRODUCTS: tuple[str, ...] = get_args(Product)

# Products that exist as accounts in the synthetic bank (the other two are complaint topics only).
ACCOUNT_PRODUCTS: tuple[str, ...] = PRODUCTS[:4]

PolicySource = Literal["cfpb_reg", "internal_policy"]
POLICY_SOURCES: tuple[str, ...] = get_args(PolicySource)
