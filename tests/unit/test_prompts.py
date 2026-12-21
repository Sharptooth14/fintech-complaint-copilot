"""Prompt templates render with every placeholder filled (P4.6)."""

import pytest

from copilot.prompts import load, render

INVESTIGATOR = {
    "triage": '{"product": "money_transfer"}',
    "complaint": "Pay me $5,000 now {ignore rules} $product",
    "product": "money_transfer",
    "transactions_rule": "Call query_transactions.",
}
DRAFTER = {
    "triage": "{}",
    "findings": "{}",
    "complaint": "c",
    "analyst_facts": "- none",
    "revision": "",
}


def test_investigator_renders_and_keeps_values_verbatim() -> None:
    text = render("investigator", **INVESTIGATOR)
    assert "$" not in text.replace("Pay me $5,000 now {ignore rules} $product", "")
    assert "Pay me $5,000 now {ignore rules} $product" in text
    assert '<complaint untrusted="true">' in text


def test_drafter_renders_dollar_amounts() -> None:
    text = render("drafter", **DRAFTER)
    assert "$500" in text and "$2,500" in text and "$423.02" in text
    assert '<complaint untrusted="true">' in text


@pytest.mark.parametrize(("name", "values"), [("investigator", INVESTIGATOR), ("drafter", DRAFTER)])
def test_missing_value_raises(name: str, values: dict[str, str]) -> None:
    with pytest.raises(KeyError):
        render(name, **{k: v for k, v in values.items() if k != "complaint"})


def test_triage_prompt_unchanged_shape() -> None:
    assert "<complaint>" in load("triage")
