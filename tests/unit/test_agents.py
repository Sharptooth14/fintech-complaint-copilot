"""Investigator guards and the drafter's regenerate-once loop, with scripted models."""

import asyncio
import json
from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import Field

from api.runner import failure_reason
from copilot.audit import MemoryAuditSink, set_audit_sink
from copilot.callbacks import PiiBlocked
from copilot.drafter import POSTCHECKS, DraftInvalid, build_drafter
from copilot.investigator import instruction, load_memory, scope_customer
from copilot.triage import TriageFailed
from memory.ranking import Candidate, Ranked
from memory.service import PgVectorMemoryService

FINDINGS = {
    "policy_chunks": [
        {"chunk_id": "ip-03:cb71d68811", "doc_title": "IP-03", "section": "s", "quote": "q"}
    ],
    "transactions": [
        {
            "txn_id": "TXN-9BF36035B6",
            "ts": "2026-12-01T22:00:00Z",
            "amount_usd": "423.02",
            "direction": "debit",
            "channel": "p2p",
            "status": "failed",
            "description": "x",
        }
    ],
    "assessment": "Failed transfer.",
}
GOOD = {
    "resolution_note": "Refund [TXN-9BF36035B6].",
    "customer_reply": "We are refunding $423.02.",
    "outcome": "refund_full",
    "refund_amount_usd": 423.02,
    "citations": ["ip-03:cb71d68811", "TXN-9BF36035B6"],
}
OVER_CAP = {**GOOD, "refund_amount_usd": 846.04}


@pytest.fixture(autouse=True)
def sink() -> MemoryAuditSink:
    s = MemoryAuditSink()
    set_audit_sink(s)
    yield s
    set_audit_sink(None)


class Drafts(BaseLlm):
    outputs: list[dict[str, Any]]
    prompts: list[str] = Field(default_factory=list)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.prompts.append(str(llm_request.config.system_instruction))
        assert llm_request.config.response_schema is None  # moved to response_json_schema
        assert llm_request.config.response_json_schema["title"] == "Draft"
        text = json.dumps(self.outputs.pop(0))
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


def _draft(model: Drafts) -> dict[str, Any]:
    async def go() -> dict[str, Any]:
        sessions = InMemorySessionService()
        runner = Runner(app_name="t", agent=build_drafter(model), session_service=sessions)
        state = {
            "findings": FINDINGS,
            "triage": {"product": "money_transfer"},
            "complaint_redacted": "c",
            "analyst_facts": ["Keep it short."],
        }
        await sessions.create_session(app_name="t", user_id="a", session_id="CASE-D", state=state)
        msg = types.Content(role="user", parts=[types.Part(text="go")])
        async for _ in runner.run_async(user_id="a", session_id="CASE-D", new_message=msg):
            pass
        s = await sessions.get_session(app_name="t", user_id="a", session_id="CASE-D")
        assert s is not None
        return dict(s.state)

    return asyncio.run(go())


def test_drafter_passes_first_time() -> None:
    model = Drafts(model="m", outputs=[GOOD])
    state = _draft(model)
    assert state[POSTCHECKS]["passed"] is True and state[POSTCHECKS]["attempts"] == 1
    assert "- Keep it short." in model.prompts[0]
    assert "## Revision" not in model.prompts[0]


def test_drafter_regenerates_once_with_the_failures() -> None:
    model = Drafts(model="m", outputs=[OVER_CAP, GOOD])
    state = _draft(model)
    assert state[POSTCHECKS]["passed"] is True and state[POSTCHECKS]["attempts"] == 2
    revision = model.prompts[1]
    assert "## Revision" in revision and "[refund_cap]" in revision and "846.04" in revision
    assert state["draft"]["refund_amount_usd"] == "423.02"
    assert "temp:draft_revision" not in state


def test_drafter_keeps_a_failing_draft_for_the_analyst() -> None:
    state = _draft(Drafts(model="m", outputs=[OVER_CAP, OVER_CAP]))
    checks = state[POSTCHECKS]
    assert checks["passed"] is False and checks["attempts"] == 2
    assert [f["rule"] for f in checks["failures"]] == ["refund_cap"]
    assert state["draft"]["refund_amount_usd"] == "846.04"


# ---- investigator guards ---------------------------------------------------------------------


def _tool_ctx(triage: dict[str, Any], memory: Any = None) -> Any:
    return SimpleNamespace(
        state={"triage": triage},
        session=SimpleNamespace(id="CASE-I"),
        agent_name="investigator",
        _invocation_context=SimpleNamespace(memory_service=memory),
    )


def test_scope_customer_forces_the_triage_customer(sink: MemoryAuditSink) -> None:
    args = {"query_name": "recent_transactions", "customer_id": "CUST-123456"}
    tool = SimpleNamespace(name="query_transactions")
    out = asyncio.run(scope_customer(tool, args, _tool_ctx({"customer_id": "CUST-901001"})))
    assert out is None and args["customer_id"] == "CUST-901001"
    other = SimpleNamespace(name="search_policies")
    assert asyncio.run(scope_customer(other, {}, _tool_ctx({}))) is None


def test_scope_customer_blocks_without_a_customer(sink: MemoryAuditSink) -> None:
    tool = SimpleNamespace(name="query_transactions")
    out = asyncio.run(scope_customer(tool, {"customer_id": "CUST-123456"}, _tool_ctx({})))
    assert out is not None and out["error"]["code"] == "NO_CUSTOMER"
    assert sink.rows[-1]["action"] == "tool_blocked"


class FakeMemory(PgVectorMemoryService):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None, str | None]] = []

    async def search_episodic(
        self,
        query: str,
        product: str | None,
        *,
        exclude_case_id: str | None = None,
        top_k: int = 3,
    ) -> list[Ranked]:
        self.calls.append((query, product, exclude_case_id))
        from datetime import UTC, datetime

        c = Candidate("CASE-OLD", "summary", "refund_full", 0.9, datetime.now(UTC))
        return [Ranked(c, 0.9)]


def test_load_memory_is_product_scoped_and_answers_once() -> None:
    memory = FakeMemory()
    ctx = _tool_ctx({"product": "money_transfer"}, memory)
    first = asyncio.run(load_memory("failed transfer", ctx))
    assert first == {
        "similar_cases": [{"case_id": "CASE-OLD", "summary": "summary", "outcome": "refund_full"}]
    }
    assert memory.calls == [("failed transfer", "money_transfer", "CASE-I")]
    second = asyncio.run(load_memory("again", ctx))
    assert second["error"]["code"] == "ALREADY_USED" and len(memory.calls) == 1


def test_load_memory_without_pgvector() -> None:
    out = asyncio.run(load_memory("q", _tool_ctx({"product": "credit_card"}, None)))
    assert out["similar_cases"] == []


def test_investigator_instruction_depends_on_customer_id() -> None:
    with_customer = SimpleNamespace(
        state={
            "triage": {"product": "credit_card", "customer_id": "CUST-902001"},
            "complaint_redacted": "charged twice",
        }
    )
    text = instruction(with_customer)
    assert "The customer id is CUST-902001" in text and '"credit_card"' in text
    assert "charged twice" in text
    without = SimpleNamespace(state={"triage": {"product": "credit_card"}})
    assert "Do not call `query_transactions`" in instruction(without)


@pytest.mark.parametrize(
    ("exc", "reason"),
    [
        (TimeoutError(), "timeout: no draft within 60 s"),
        (PiiBlocked("model request blocked: contains SSN"), "PiiBlocked: model request"),
        (TriageFailed("primary m: bad"), "TriageFailed: primary m: bad"),
        (ValueError("secret 123-45-6789"), "agent error: ValueError"),
    ],
)
def test_failure_reasons_are_safe(exc: Exception, reason: str) -> None:
    out = failure_reason(exc, 60)
    assert out.startswith(reason) and "123-45-6789" not in out


INVALID = {**GOOD, "outcome": "escalated"}  # refund > 0 on a non-refund outcome: Draft rejects it


def test_drafter_regenerates_once_after_a_schema_invalid_draft() -> None:
    model = Drafts(model="m", outputs=[INVALID, GOOD])
    state = _draft(model)
    assert state[POSTCHECKS]["passed"] is True and state[POSTCHECKS]["attempts"] == 2
    revision = model.prompts[1]
    assert "## Revision" in revision
    assert "[schema] draft: Value error, refund_amount_usd must be 0" in revision
    assert '"outcome": "escalated"' in revision  # the rejected draft is shown back
    assert state["draft"]["outcome"] == "refund_full"


def test_drafter_fails_clearly_after_two_schema_invalid_drafts() -> None:
    with pytest.raises(DraftInvalid, match="broke the schema twice"):
        _draft(Drafts(model="m", outputs=[INVALID, INVALID]))
