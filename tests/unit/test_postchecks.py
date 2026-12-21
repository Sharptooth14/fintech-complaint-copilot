"""Deterministic post-checks on drafts (P4.9)."""

from decimal import Decimal
from typing import Any

import pytest

from copilot.postchecks import failures_for_prompt, refund_cap, run_postchecks
from copilot.schemas import Draft, Findings

CHUNK = {
    "chunk_id": "ip-03:cb71d68811",
    "doc_title": "IP-03",
    "section": "Failed transfers",
    "quote": "Reverse failed transfers.",
}


def txn(txn_id: str, amount: str, direction: str = "debit", channel: str = "card") -> dict:
    return {
        "txn_id": txn_id,
        "ts": "2026-12-10T09:00:00Z",
        "amount_usd": amount,
        "direction": direction,
        "channel": channel,
        "status": "success",
        "description": "x",
        "related_txn_id": None,
    }


def findings(*txns: dict) -> Findings:
    return Findings.model_validate(
        {"policy_chunks": [CHUNK], "transactions": list(txns), "assessment": "a"}
    )


def draft(citations: list[str], refund: str = "0", **kw: Any) -> Draft:
    outcome = "refund_full" if Decimal(refund) > 0 else "denied"
    base = {
        "resolution_note": "Note.",
        "customer_reply": "Dear customer, we reviewed your complaint.",
        "outcome": outcome,
        "refund_amount_usd": refund,
        "citations": citations,
    }
    return Draft.model_validate({**base, **kw})


# ---- refund cap ------------------------------------------------------------------------------

FAILED_TRANSFER = findings(txn("TXN-9BF36035B6", "423.02", channel="p2p"))
DUPLICATE = findings(txn("TXN-EFA7C048CD", "326.07"), txn("TXN-8DDF3A024C", "326.07"))
LATE_FEE = findings(
    txn("TXN-A4591EF9D5", "250.00", direction="credit", channel="online"),  # the payment
    txn("TXN-429098B354", "32.00", channel="fee"),  # late fee
    txn("TXN-E0C8126CD3", "4.10", channel="fee"),  # interest
)
AUTOPAY = findings(
    txn("TXN-CB2C0F4B1D", "164.40", channel="ach"), txn("TXN-696389049C", "25.00", channel="fee")
)


@pytest.mark.parametrize(
    ("f", "cited", "cap"),
    [
        (FAILED_TRANSFER, ["TXN-9BF36035B6"], "423.02"),
        (DUPLICATE, ["TXN-EFA7C048CD", "TXN-8DDF3A024C"], "326.07"),  # one charge, not two
        (LATE_FEE, ["TXN-A4591EF9D5", "TXN-429098B354", "TXN-E0C8126CD3"], "36.10"),  # fees only
        (LATE_FEE, ["TXN-429098B354"], "32.00"),
        (AUTOPAY, ["TXN-CB2C0F4B1D", "TXN-696389049C"], "189.40"),
        (FAILED_TRANSFER, ["ip-03:cb71d68811"], "0"),  # nothing cited -> nothing refundable
        (findings(), ["ip-03:cb71d68811"], "0"),
    ],
)
def test_refund_cap(f: Findings, cited: list[str], cap: str) -> None:
    assert refund_cap(draft(cited), f) == Decimal(cap)


def test_refund_within_cap_passes() -> None:
    r = run_postchecks(draft(["ip-03:cb71d68811", "TXN-9BF36035B6"], "423.02"), FAILED_TRANSFER)
    assert r.passed, r.failures


def test_refund_over_cap_fails() -> None:
    r = run_postchecks(draft(["TXN-EFA7C048CD", "TXN-8DDF3A024C"], "652.14"), DUPLICATE)
    assert [f.rule for f in r.failures] == ["refund_cap"]
    assert "326.07" in r.failures[0].detail


def test_refund_without_any_transaction_fails() -> None:
    r = run_postchecks(draft(["ip-03:cb71d68811"], "50"), findings())
    assert [f.rule for f in r.failures] == ["refund_cap"]


# ---- citations -------------------------------------------------------------------------------


def test_unresolved_citation_fails() -> None:
    r = run_postchecks(draft(["ip-03:cb71d68811", "TXN-0000000000"]), FAILED_TRANSFER)
    assert [f.rule for f in r.failures] == ["citations"]
    assert "TXN-0000000000" in r.failures[0].detail


def test_unknown_id_in_text_fails() -> None:
    d = draft(
        ["ip-03:cb71d68811"],
        resolution_note="Per ip-09:abcdef1234 we refund TXN-ABCDEF1234.",
    )
    r = run_postchecks(d, FAILED_TRANSFER)
    assert len(r.failures) == 1 and r.failures[0].rule == "citations"
    assert "ip-09:abcdef1234" in r.failures[0].detail and "TXN-ABCDEF1234" in r.failures[0].detail


def test_known_ids_in_text_pass() -> None:
    d = draft(
        ["ip-03:cb71d68811", "TXN-9BF36035B6"],
        "423.02",
        resolution_note="TXN-9BF36035B6 failed; ip-03:cb71d68811 requires reversal.",
    )
    assert run_postchecks(d, FAILED_TRANSFER).passed


# ---- PII -------------------------------------------------------------------------------------


def test_placeholder_in_reply_fails() -> None:
    d = draft(["ip-03:cb71d68811"], customer_reply="We will call <PHONE_1> tomorrow.")
    r = run_postchecks(d, FAILED_TRANSFER)
    assert [f.rule for f in r.failures] == ["pii"]
    assert "<PHONE_1>" in r.failures[0].detail


def test_placeholder_in_note_is_allowed() -> None:
    d = draft(["ip-03:cb71d68811"], resolution_note="Customer gave <PHONE_1> for callback.")
    assert run_postchecks(d, FAILED_TRANSFER).passed


@pytest.mark.parametrize("field", ["customer_reply", "resolution_note"])
def test_raw_pii_fails_without_echoing_it(field: str) -> None:
    d = draft(["ip-03:cb71d68811"], **{field: "Your SSN 123-45-6789 is on file."})
    r = run_postchecks(d, FAILED_TRANSFER)
    assert [f.rule for f in r.failures] == ["pii"]
    assert "SSN" in r.failures[0].detail and "123-45-6789" not in r.failures[0].detail


# ---- approval flags --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("amount", "senior", "manager"),
    [
        ("0", False, False),
        ("500.00", False, False),
        ("500.01", True, False),
        ("2500.01", True, True),
    ],
)
def test_approval_flags(amount: str, senior: bool, manager: bool) -> None:
    big = findings(txn("TXN-9BF36035B6", "3000.00", channel="p2p"))
    r = run_postchecks(draft(["TXN-9BF36035B6"], amount), big)
    assert r.passed
    assert (r.requires_senior_approval, r.requires_manager_approval) == (senior, manager)


def test_failures_for_prompt_lists_each_failure() -> None:
    d = draft(["TXN-0000000000"], "10", customer_reply="Call <PHONE_1>.")
    text = failures_for_prompt(run_postchecks(d, FAILED_TRANSFER))
    assert text.count("\n- [") == 2 and "[citations]" in text and "[refund_cap]" in text
    assert "[pii]" in text
