"""Fine-tuning data helpers: urgency rules, customer_id injection, chat format (P6.4, P6.6)."""

import json
import random
import re
from typing import get_args

import pytest

from common.taxonomy import PRODUCTS
from copilot.prompts import load
from copilot.schemas import CUSTOMER_ID_PATTERN, RegulationHint, TriageResult
from datagen.cfpb import (
    ID_TEMPLATES,
    chat_example,
    inject_customer_id,
    load_label_maps,
    rule_reason,
    rule_urgency,
)

TEXT = (
    "I was charged twice for the same purchase. The bank said it would fix it. "
    "Nothing happened after three calls! Now I am out {$45.00}."
)


@pytest.mark.parametrize(
    "narrative",
    [
        "Someone used my card, this is fraud.",
        "My car was repossessed without notice.",
        "They said they would sue me over a debt I do not owe.",
        "I am a veteran and this lender ignored my SCRA rights.",
        "A transaction I never made was unauthorized.",
    ],
)
def test_high_words(narrative: str) -> None:
    assert rule_urgency(narrative, "Other", "") == "high"


@pytest.mark.parametrize(
    "narrative",
    [
        "My statement shows a late fee I think is wrong.",
        "The issuer took a long time to issue my refund.",  # "issue" is not "sue"
        "I pursued this for months.",  # "sued" inside a word
        "Customer service was rude and unhelpful.",
    ],
)
def test_no_rule_fires(narrative: str) -> None:
    assert rule_urgency(narrative, "Fees or interest", "") is None


def test_issue_and_sub_issue_rules() -> None:
    assert rule_urgency("text", "Fraud or scam", "") == "high"
    assert rule_urgency("text", "x", "Transaction was not authorized") == "high"
    assert rule_reason("text", "x", "Transaction was not authorized").startswith("sub_issue:")
    assert rule_reason("this was fraudulent", "x", "") == "word:fraudulent"


def test_injection_inserts_one_valid_id_at_a_boundary() -> None:
    rng = random.Random(0)
    positions = set()
    for _ in range(200):
        out, cid = inject_customer_id(TEXT, rng)
        assert re.fullmatch(CUSTOMER_ID_PATTERN, cid)
        assert out.count(cid) == 1
        assert re.findall(r"CUST-\d{6}", out) == [cid]
        # Removing the inserted sentence gives back the original text.
        sentence = next(t.format(cid=cid) for t in ID_TEMPLATES if t.format(cid=cid) in out)
        assert " ".join(out.replace(sentence, "").split()) == " ".join(TEXT.split())
        positions.add(out.index(cid) * 4 // len(out))
    assert len(positions) >= 3  # start, middle and end all occur


def test_injection_is_deterministic() -> None:
    assert inject_customer_id(TEXT, random.Random(7)) == inject_customer_id(TEXT, random.Random(7))


def test_chat_example_matches_runtime_format() -> None:
    label = TriageResult(
        product="credit_card",
        sub_product="general_purpose_card",
        issue="billing_dispute",
        urgency="medium",
        regulation_hint="reg_z",
        customer_id=None,
    )
    ex = chat_example(TEXT, label, split="train")
    system, user, assistant = ex["messages"]
    assert system == {"role": "system", "content": load("triage_ft")}
    assert user["content"] == f"<complaint>\n{TEXT}\n</complaint>"
    assert list(json.loads(assistant["content"])) == list(TriageResult.model_fields)
    assert json.loads(assistant["content"])["customer_id"] is None
    assert TriageResult.model_validate_json(assistant["content"]) == label
    assert ex["split"] == "train"


def test_label_maps_cover_the_taxonomy_and_match_the_prompt() -> None:
    maps = load_label_maps()
    prompt = load("triage")
    assert {p for p, _ in maps.product.values()} == set(PRODUCTS)
    for product in PRODUCTS:
        for sub in maps.sub_products(product) - {"other"}:
            assert re.fullmatch(r"[a-z_]+", sub)
            assert re.search(rf"\b{sub}\b", prompt), sub
    for issue in maps.issues():
        assert re.fullmatch(r"[a-z_]+", issue)
        assert re.search(rf"\b{issue}\b", prompt), issue
    for _, _, hint in maps.regulation:
        assert hint in get_args(RegulationHint)


def test_mapping_rules() -> None:
    maps = load_label_maps()
    assert maps.map_product("Credit card", "Store credit card") == ("credit_card", "store_card")
    assert maps.map_product("Prepaid card", "Gift card") is None  # dropped
    assert maps.map_product("Mortgage", "FHA mortgage") is None
    assert maps.map_issue("Trouble using the card") == "trouble_using_card"
    assert maps.map_issue("Some new CFPB issue") == "other"
    assert maps.regulation_hint("credit_card", "incorrect_information_on_report") == "fcra"
    assert maps.regulation_hint("credit_card", "billing_dispute") == "reg_z"
    assert maps.regulation_hint("checking_savings", "opening_an_account") == "none"
    assert maps.regulation_hint("debt_collection", "other") == "fdcpa"
    assert maps.regulation_hint("consumer_loan", "repossession") == "none"
