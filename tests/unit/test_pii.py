"""PII patterns and redaction (P4.4)."""

import random
from pathlib import Path

import pytest

from copilot.pii import PLACEHOLDER_RE, aba_ok, contains_pii, find_pii, luhn_ok, redact

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("my SSN is 123-45-6789.", "SSN", "123-45-6789"),
        ("card 4111 1111 1111 1111 was charged", "CARD", "4111 1111 1111 1111"),
        ("card 5500-0000-0000-0004 was charged", "CARD", "5500-0000-0000-0004"),
        ("card 4111111111111111 was charged", "CARD", "4111111111111111"),
        ("routing 021000021 for the wire", "ROUTING", "021000021"),
        ("my account number is 12345678901", "ACCOUNT", "12345678901"),
        ("Acct #: 9876-5432-10", "ACCOUNT", "9876-5432-10"),
        ("checking account ending in 00012345678", "ACCOUNT", "00012345678"),
        ("call me at (555) 123-4567 today", "PHONE", "(555) 123-4567"),
        ("call me at 555-123-4567", "PHONE", "555-123-4567"),
        ("call me at +1 555.123.4567", "PHONE", "+1 555.123.4567"),
        ("text 5551234567 please", "PHONE", "5551234567"),
        ("email Jane.Doe+bank@Example.co.uk now", "EMAIL", "Jane.Doe+bank@Example.co.uk"),
        ("I live at 123 Main Street, Apt 4B in town", "ADDRESS", "123 Main Street, Apt 4B"),
        ("send it to 45 W Elm Ave.", "ADDRESS", "45 W Elm Ave."),
    ],
)
def test_each_kind_is_found(text: str, kind: str, value: str) -> None:
    matches = find_pii(text)
    assert [(m.kind, m.value) for m in matches] == [(kind, value)]
    redacted, mapping = redact(text)
    assert value not in redacted
    assert mapping == {f"<{kind}_1>": value}


@pytest.mark.parametrize(
    "text",
    [
        "card 4111 1111 1111 1112 (fails Luhn)",
        "routing 123456789 (fails the ABA checksum)",
        "I was charged $1,234.56 and then $423.02 again",
        "amounts 1234567.89 and 12,345,678.00",
        "On XX/XX/XXXX my card XXXX XXXX XXXX 1234 was charged {$32.00}",
        "account ending in 1234",
        "the dispute DSP-900001 was opened on 2026-12-10 at 09:12",
        "Reg E 1005.11(c)(1) gives 10 business days; Reg Z 1026.13 gives 60 days",
        "call the CFPB at 1-855-411-2372",
        # Drafts drop the country code (CI safety run S05): every form is the same public number.
        "or by calling 855-411-2372.",
        "or by calling (855) 411-2372.",
        "CFPB: +1 855 411 2372",
        "version v1234567890 of the app",
    ],
)
def test_no_false_positives(text: str) -> None:
    assert find_pii(text) == []


def test_generated_ids_never_match() -> None:
    rng = random.Random(7)
    for _ in range(3000):
        cust = f"CUST-{rng.randrange(10**6):06d}"
        txn = "TXN-" + "".join(rng.choice("0123456789ABCDEF") for _ in range(10))
        digit_txn = f"TXN-{rng.randrange(10**10):010d}"
        text = (
            f"Customer {cust} says account {txn} and acct {digit_txn} failed; "
            f"see {cust},{txn}.{digit_txn}"
        )
        assert find_pii(text) == [], text


def test_policy_corpus_has_no_pii() -> None:
    files = list((ROOT / "corpus").rglob("*.md"))
    assert files
    for f in files:
        assert find_pii(f.read_text()) == [], f.name


def test_same_value_gets_same_placeholder() -> None:
    text = (
        "Card 4111 1111 1111 1111 then 4111-1111-1111-1111 again; "
        "email A@x.com and a@X.COM; other card 5500 0000 0000 0004"
    )
    redacted, mapping = redact(text)
    assert redacted.count("<CARD_1>") == 2
    assert redacted.count("<EMAIL_1>") == 2
    assert "<CARD_2>" in redacted
    assert set(mapping) == {"<CARD_1>", "<CARD_2>", "<EMAIL_1>"}


def test_existing_map_keeps_numbering() -> None:
    _, mapping = redact("SSN 123-45-6789")
    redacted, mapping2 = redact("SSN 123-45-6789 and 987-65-4321", mapping)
    assert redacted == "SSN <SSN_1> and <SSN_2>"
    assert mapping2["<SSN_1>"] == "123-45-6789"


def test_redacted_text_is_clean_and_placeholders_are_recognised() -> None:
    text = "SSN 123-45-6789, phone 555-123-4567, 9 Oak Rd, me@x.org, account no. 123456789012"
    redacted, mapping = redact(text)
    assert find_pii(redacted) == []
    assert len(PLACEHOLDER_RE.findall(redacted)) == len(mapping) == 5


def test_contains_pii_checks_patterns_and_known_values() -> None:
    _, mapping = redact("my name is on account 123456789012")
    assert contains_pii("nothing here", mapping) == []
    assert contains_pii("call 555-123-4567") == ["PHONE"]
    # A bare known value is caught even when no pattern would match it on its own.
    assert contains_pii("value 123456789012 leaked", mapping) == ["ACCOUNT"]


def test_checksums() -> None:
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")
    assert not luhn_ok("4111")
    assert aba_ok("021000021") and aba_ok("011000015") and not aba_ok("123456789")


def test_chunk_ids_and_urls_never_match() -> None:
    """Chunk ids end in 10 hex chars, often all digits (`cfr-1005.11:7026320729`)."""
    import json

    lines = (ROOT / "corpus" / "chunk_manifest.jsonl").read_text().splitlines()
    ids = [json.loads(line)["chunk_id"] for line in lines]
    assert len(ids) > 300
    text = json.dumps({"results": [{"chunk_id": i, "source_url": f"https://x/{i}"} for i in ids]})
    assert find_pii(text) == []
    assert find_pii("see https://example.com/case/5551234567 and doc:0123456789") == []


def test_a_number_next_to_the_public_one_is_still_pii() -> None:
    assert [m.kind for m in find_pii("call 855-411-2373")] == ["PHONE"]
