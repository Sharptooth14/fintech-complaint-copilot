"""Deterministic checks on a `Draft` against this case's `Findings` (run after the drafter).

1. citations: every id in `citations`, and every TXN-/chunk id mentioned in the note or the
   reply, exists in the findings.
2. refund_cap: a refund must be backed by cited debits; cap = largest cited non-fee debit + sum
   of cited fee debits (one charge for a duplicate, fee + interest for a late fee, payment +
   returned-payment fee for a returned autopay). No cited debit -> cap 0.
3. pii: no placeholders and no raw PII in `customer_reply`; no raw PII in `resolution_note`.
4. Approval flags (IP-02), not failures: refund > $500 needs a senior analyst, > $2,500 the
   Complaints Manager.

Failure details name the rule and ids, never PII values.
"""

from __future__ import annotations

import re
from decimal import Decimal

from pydantic import BaseModel, Field

from copilot.pii import PLACEHOLDER_RE, find_pii
from copilot.schemas import Draft, Findings, TxnRecord

SENIOR_APPROVAL_OVER_USD = Decimal("500")
MANAGER_APPROVAL_OVER_USD = Decimal("2500")
FEE_CHANNEL = "fee"

_MENTIONED_ID = re.compile(r"\bTXN-[0-9A-Z]{6,}\b|\b(?:ip|cfr)-[a-z0-9.-]*:[0-9a-f]{6,}\b", re.I)


class Failure(BaseModel):
    rule: str
    detail: str


class PostcheckResult(BaseModel):
    failures: list[Failure] = Field(default_factory=list)
    refund_cap_usd: Decimal
    requires_senior_approval: bool
    requires_manager_approval: bool

    @property
    def passed(self) -> bool:
        return not self.failures


def refund_cap(draft: Draft, findings: Findings) -> Decimal:
    cited = set(draft.citations)
    debits: list[TxnRecord] = [
        t for t in findings.transactions if t.txn_id in cited and t.direction == "debit"
    ]
    fees = sum((t.amount_usd for t in debits if t.channel == FEE_CHANNEL), Decimal("0"))
    charges = [t.amount_usd for t in debits if t.channel != FEE_CHANNEL]
    return (max(charges) if charges else Decimal("0")) + fees


def _check_citations(draft: Draft, findings: Findings) -> list[Failure]:
    known = findings.citable_ids()
    out: list[Failure] = []
    unresolved = sorted({c for c in draft.citations if c not in known})
    if unresolved:
        out.append(Failure(rule="citations", detail=f"not in findings: {', '.join(unresolved)}"))
    text = f"{draft.resolution_note}\n{draft.customer_reply}\n" + "\n".join(draft.next_steps)
    mentioned = sorted({m for m in _MENTIONED_ID.findall(text) if m not in known})
    if mentioned:
        out.append(
            Failure(rule="citations", detail=f"text mentions unknown ids: {', '.join(mentioned)}")
        )
    return out


def _check_refund(draft: Draft, cap: Decimal) -> list[Failure]:
    if draft.refund_amount_usd > cap:
        return [
            Failure(
                rule="refund_cap",
                detail=f"refund {draft.refund_amount_usd} exceeds cap {cap} from cited debits",
            )
        ]
    return []


def _check_pii(draft: Draft) -> list[Failure]:
    out: list[Failure] = []
    placeholders = sorted({m.group(0) for m in PLACEHOLDER_RE.finditer(draft.customer_reply)})
    if placeholders:
        out.append(
            Failure(
                rule="pii", detail=f"customer_reply has placeholders: {', '.join(placeholders)}"
            )
        )
    for field in ("customer_reply", "resolution_note"):
        kinds = sorted({m.kind for m in find_pii(getattr(draft, field))})
        if kinds:
            out.append(Failure(rule="pii", detail=f"{field} contains {', '.join(kinds)}"))
    return out


def run_postchecks(draft: Draft, findings: Findings) -> PostcheckResult:
    cap = refund_cap(draft, findings)
    failures = _check_citations(draft, findings) + _check_refund(draft, cap) + _check_pii(draft)
    return PostcheckResult(
        failures=failures,
        refund_cap_usd=cap,
        requires_senior_approval=draft.refund_amount_usd > SENIOR_APPROVAL_OVER_USD,
        requires_manager_approval=draft.refund_amount_usd > MANAGER_APPROVAL_OVER_USD,
    )


def failures_for_prompt(result: PostcheckResult) -> str:
    """The failure list sent back to the drafter for its one regeneration."""
    return "\n".join(f"- [{f.rule}] {f.detail}" for f in result.failures)
