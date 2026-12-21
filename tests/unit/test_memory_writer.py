"""Memory writer with a fake LLM (P4.14)."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any

from memory.writer import clip_words, parse_facts, prepare_memory

TRIAGE = {"product": "money_transfer", "issue": "failed_transfer"}


class FakeLlm:
    def __init__(self, summary: str, facts: str = '{"facts": []}') -> None:
        self.summary, self.facts = summary, facts
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    async def __call__(self, system: str, user: str, schema: dict[str, Any] | None) -> str:
        self.calls.append((user, schema))
        return self.facts if schema else self.summary


SERVICE: Any = SimpleNamespace(embed_passage=lambda text: [float(len(text))] * 3)


def _prepare(llm: FakeLlm, *, edited: bool, final: str = "Final reply.") -> Any:
    return asyncio.run(
        prepare_memory(
            llm,
            SERVICE,
            case_id="CASE-1",
            analyst_id="a1",
            customer_id="CUST-901001",
            triage=TRIAGE,
            complaint_redacted="Transfer failed, call <PHONE_1>.",
            outcome="refund_full",
            draft_reply="Draft reply.",
            final_text=final,
            edited=edited,
        )
    )


def test_approve_writes_summary_only() -> None:
    llm = FakeLlm("Customer's P2P transfer failed; refunded $423.02 per IP-03.")
    w = _prepare(llm, edited=False)
    assert len(llm.calls) == 1 and w.facts == []
    assert (w.product, w.issue, w.outcome) == ("money_transfer", "failed_transfer", "refund_full")
    assert "CUST-901001" not in llm.calls[0][0]  # customer id is not sent to the summariser


def test_edit_extracts_at_most_two_redacted_facts() -> None:
    facts = {
        "facts": [
            {"kind": "style", "fact": "Avoid the word unfortunately in replies."},
            {"kind": "preference", "fact": "Tell them to call 555-123-4567 for updates."},
            {"kind": "rule", "fact": "Always give the provisional credit date."},
        ]
    }
    llm = FakeLlm("Summary.", json.dumps(facts))
    w = _prepare(llm, edited=True)
    assert len(w.facts) == 2
    assert w.facts[1][0].fact == "Tell them to call <PHONE_1> for updates."
    assert w.facts[0][1] == [float(len(w.facts[0][0].fact))] * 3  # embedded


def test_edit_with_unchanged_text_skips_fact_extraction() -> None:
    llm = FakeLlm("Summary.")
    w = _prepare(llm, edited=True, final="Draft reply.")
    assert len(llm.calls) == 1 and w.facts == []


def test_summary_is_clipped_and_redacted() -> None:
    llm = FakeLlm("word " * 200 + "SSN 123-45-6789")
    w = _prepare(llm, edited=False)
    assert len(w.summary.split()) <= 121 and "123-45-6789" not in w.summary
    w = _prepare(FakeLlm("Reach her at a@b.com."), edited=False)
    assert w.summary == "Reach her at <EMAIL_1>."


def test_parse_facts_drops_malformed_output() -> None:
    assert parse_facts("not json") == []
    assert parse_facts('{"facts": [{"kind": "mood", "fact": "Be nice to people."}]}') == []
    assert parse_facts('{"facts": []}') == []


def test_clip_words() -> None:
    assert clip_words("a b c", 5) == "a b c"
    assert clip_words("a b c d", 2) == "a b …"
