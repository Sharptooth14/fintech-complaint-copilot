"""Triage metrics (Phase 6): invalid outputs count against every field."""

import json

import pytest

from evals.triage_metrics import confused_pairs, parse, score

GOLD = {
    "product": "credit_card",
    "sub_product": "general_purpose_card",
    "issue": "billing_dispute",
    "urgency": "medium",
    "regulation_hint": "reg_z",
    "customer_id": None,
}
OTHER = {**GOLD, "product": "checking_savings", "issue": "managing_an_account"}


def test_parse_accepts_fence_and_rejects_bad_json() -> None:
    assert parse(json.dumps(GOLD)) == GOLD
    assert parse("```json\n" + json.dumps(GOLD) + "\n```") == GOLD
    assert parse('{"product": "credit_card"}') is None  # missing fields
    assert parse(json.dumps({**GOLD, "urgency": "urgent"})) is None
    assert parse("Sure! " + json.dumps(GOLD)) is None


def test_perfect_and_invalid() -> None:
    perfect = score([GOLD, OTHER], [json.dumps(GOLD), json.dumps(OTHER)])
    assert perfect["json_valid"] == 1.0
    assert perfect["product_macro_f1"] == 1.0
    assert perfect["customer_id_exact"] == 1.0
    half = score([GOLD, OTHER], [json.dumps(GOLD), "not json"])
    assert half["json_valid"] == 0.5
    assert half["urgency_accuracy"] == 0.5
    assert half["product_macro_f1"] == pytest.approx(0.5)  # f1(cc)=1, f1(checking)=0


def test_partial_predictions_score_only_their_fields() -> None:
    preds = [{"product": "credit_card", "issue": "billing_dispute"}] * 2
    out = score([GOLD, OTHER], preds, raw=False)
    assert "json_valid" not in out and "urgency_accuracy" not in out
    assert out["product_accuracy"] == 0.5


def test_confused_pairs() -> None:
    preds = [OTHER, OTHER, None]
    assert confused_pairs([GOLD, GOLD, GOLD], preds, "issue") == [
        ("billing_dispute", "managing_an_account", 2),
        ("billing_dispute", "__invalid__", 1),
    ]
