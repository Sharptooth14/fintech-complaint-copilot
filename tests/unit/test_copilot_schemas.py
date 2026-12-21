"""Draft TriageResult and the JSON schema sent to the model server for constrained decoding."""

import json
from decimal import Decimal

import jsonschema
import pytest
from pydantic import ValidationError

from common.taxonomy import PRODUCTS
from copilot.schemas import Draft, Findings, TriageResult, triage_json_schema

VALID = {
    "product": "credit_card",
    "sub_product": "general_purpose_card",
    "issue": "billing_dispute",
    "urgency": "medium",
    "regulation_hint": "reg_z",
    "customer_id": None,
}


def test_valid_result_parses() -> None:
    assert TriageResult.model_validate(VALID).product == "credit_card"
    assert TriageResult.model_validate({**VALID, "customer_id": "CUST-004517"}).customer_id


@pytest.mark.parametrize(
    "change",
    [
        {"product": "mortgage"},
        {"urgency": "urgent"},
        {"regulation_hint": "reg_x"},
        {"customer_id": "CUST-123"},
        {"customer_id": "cust-004517"},
        {"sub_product": ""},
        {"extra": "field"},
    ],
)
def test_invalid_result_rejected(change: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        TriageResult.model_validate({**VALID, **change})


def test_schema_requires_every_field_in_order() -> None:
    schema = triage_json_schema()
    assert schema["required"] == list(TriageResult.model_fields)
    assert list(schema["properties"]) == schema["required"]
    assert set(schema["properties"]["product"]["enum"]) == set(PRODUCTS)


def test_schema_agrees_with_model() -> None:
    schema = triage_json_schema()
    jsonschema.validate(VALID, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({k: v for k, v in VALID.items() if k != "customer_id"}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**VALID, "customer_id": "CUST-1"}, schema)
    json.dumps(schema)  # serializable as a response_format payload


# ---- Findings and Draft ---------------------------------------------------------------------

TXN = {
    "txn_id": "TXN-9BF36035B6",
    "ts": "2026-12-10T09:12:00Z",
    "amount_usd": 423.02,
    "direction": "debit",
    "channel": "p2p",
    "status": "failed",
    "description": "P2P TRANSFER",
    "related_txn_id": None,
}
CHUNK = {
    "chunk_id": "ip-03:cb71d68811",
    "doc_title": "IP-03 Electronic fund transfer errors",
    "section": "Failed transfers",
    "quote": "A failed transfer that debited the account must be reversed.",
}
FINDINGS = {
    "policy_chunks": [CHUNK],
    "transactions": [TXN],
    "similar_cases": [{"case_id": "CASE-0001", "outcome": "refund_full"}],
    "assessment": "The transfer failed and was not reversed.",
    "disputed_amount_usd": "423.02",
}
DRAFT = {
    "resolution_note": "Failed transfer, not reversed; refund per IP-03.",
    "customer_reply": "We are refunding your transfer.",
    "outcome": "refund_full",
    "refund_amount_usd": 423.02,
    "citations": ["ip-03:cb71d68811", "TXN-9BF36035B6"],
    "next_steps": ["Post the credit"],
}


def test_findings_parses_and_lists_citable_ids() -> None:
    f = Findings.model_validate(FINDINGS)
    assert f.transactions[0].amount_usd == Decimal("423.02")
    assert f.disputed_amount_usd == Decimal("423.02")
    assert f.citable_ids() == {"ip-03:cb71d68811", "TXN-9BF36035B6"}


def test_findings_minimal_has_empty_lists() -> None:
    f = Findings.model_validate({"policy_chunks": [], "assessment": "Nothing found."})
    assert f.transactions == [] and f.similar_cases == [] and f.disputed_amount_usd is None


@pytest.mark.parametrize(
    ("raw", "cents"),
    [(423.02, "423.02"), (0.1 + 0.2, "0.30"), ("10.005", "10.01"), (7, "7.00")],
)
def test_money_rounds_to_cents(raw: object, cents: str) -> None:
    f = Findings.model_validate({**FINDINGS, "disputed_amount_usd": raw})
    assert f.disputed_amount_usd == Decimal(cents)
    assert str(f.disputed_amount_usd) == cents


@pytest.mark.parametrize(
    "change",
    [
        {"disputed_amount_usd": -1},
        {"disputed_amount_usd": 10_000_000},
        {"transactions": [{**TXN, "direction": "sideways"}]},
        {"transactions": [{**TXN, "status": "done"}]},
        {"transactions": [{**TXN, "extra": 1}]},
        {"similar_cases": [{"case_id": "C", "outcome": "refund_full"}] * 4},
        {"similar_cases": [{"case_id": "C", "outcome": "won"}]},
        {"assessment": ""},
        {"policy_chunks": [{**CHUNK, "quote": ""}]},
    ],
)
def test_invalid_findings_rejected(change: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Findings.model_validate({**FINDINGS, **change})


def test_draft_parses() -> None:
    d = Draft.model_validate(DRAFT)
    assert d.refund_amount_usd == Decimal("423.02")


@pytest.mark.parametrize(
    "change",
    [
        {"outcome": "refund_partial", "refund_amount_usd": 0},
        {"outcome": "denied", "refund_amount_usd": 10},
        {"outcome": "escalated", "refund_amount_usd": 0.01},
        {"citations": []},
        {"outcome": "approved"},
        {"customer_reply": "   "},
        {"next_steps": ["x"] * 9},
    ],
)
def test_invalid_draft_rejected(change: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Draft.model_validate({**DRAFT, **change})


def test_denied_draft_defaults_to_zero_refund() -> None:
    raw = {k: v for k, v in DRAFT.items() if k != "refund_amount_usd"}
    d = Draft.model_validate({**raw, "outcome": "denied"})
    assert d.refund_amount_usd == Decimal("0.00")


def test_money_is_a_plain_number_in_the_model_facing_schema() -> None:
    props = Draft.model_json_schema()["properties"]
    assert props["refund_amount_usd"]["type"] == "number"
    assert "anyOf" not in props["refund_amount_usd"]
    txn = Findings.model_json_schema()["$defs"]["TxnRecord"]["properties"]
    assert txn["amount_usd"]["type"] == "number"


def test_money_dumps_as_exact_strings_in_python_mode() -> None:
    f = Findings.model_validate(FINDINGS)
    dumped = f.model_dump()
    assert dumped["disputed_amount_usd"] == "423.02"
    assert dumped["transactions"][0]["amount_usd"] == "423.02"
    json.dumps(dumped)  # session state must be JSON-serialisable
    assert Findings.model_validate(dumped) == f
