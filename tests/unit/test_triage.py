"""TriageAgent retry and fallback with scripted models (P4.7)."""

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from google.adk.agents import SequentialAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import Field

from copilot.audit import MemoryAuditSink, set_audit_sink
from copilot.callbacks import METRICS
from copilot.prompts import load
from copilot.redactor import COMPLAINT_RAW, build_redactor
from copilot.schemas import TriageResult, triage_json_schema
from copilot.triage import (
    CUSTOMER_ID_HINT,
    TRIAGE,
    TRIAGE_META,
    TriageAgent,
    TriageFailed,
    build_request,
    parse,
)

GOOD = {
    "product": "money_transfer",
    "sub_product": "p2p",
    "issue": "failed_transfer",
    "urgency": "high",
    "regulation_hint": "reg_e",
    "customer_id": "CUST-901001",
}


class Scripted(BaseLlm):
    """Returns the scripted outputs in order; an Exception item is raised instead."""

    outputs: list[Any]
    requests: list[LlmRequest] = Field(default_factory=list)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.requests.append(llm_request)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=out)]))


def _run(agent: TriageAgent, raw: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    async def go() -> dict[str, Any]:
        sessions = InMemorySessionService()
        root = SequentialAgent(name="root", sub_agents=[build_redactor(), agent])
        runner = Runner(app_name="t", agent=root, session_service=sessions)
        await sessions.create_session(app_name="t", user_id="a1", session_id="CASE-T2")
        msg = types.Content(role="user", parts=[types.Part(text="New complaint.")])
        async for _ in runner.run_async(
            user_id="a1",
            session_id="CASE-T2",
            new_message=msg,
            state_delta={COMPLAINT_RAW: raw, **(extra or {})},
        ):
            pass
        s = await sessions.get_session(app_name="t", user_id="a1", session_id="CASE-T2")
        assert s is not None
        return dict(s.state)

    return asyncio.run(go())


@pytest.fixture(autouse=True)
def sink() -> MemoryAuditSink:
    s = MemoryAuditSink()
    set_audit_sink(s)
    yield s
    set_audit_sink(None)


def test_bad_then_good_json_retries_with_the_error(sink: MemoryAuditSink) -> None:
    model = Scripted(model="local", outputs=['{"product": "mortgage"}', json.dumps(GOOD)])
    agent = TriageAgent(name="triage", model=model, fallback=Scripted(model="gem", outputs=[]))
    state = _run(agent, "My SSN 123-45-6789; transfer failed. CUST-901001")
    assert state[TRIAGE] == GOOD
    assert state[TRIAGE_META]["stages"] == ["primary", "retry"]
    assert state[TRIAGE_META]["fallback"] is False
    # The retry carries the previous output and the validation error, not the raw complaint.
    retry = model.requests[1]
    assert [c.role for c in retry.contents] == ["user", "model", "user"]
    feedback = retry.contents[2].parts[0].text
    assert "product" in feedback and "invalid" in feedback
    first = model.requests[0].contents[0].parts[0].text
    assert "<SSN_1>" in first and "123-45-6789" not in first
    assert state[METRICS]["triage"]["model_calls"] == 2
    assert [r["action"] for r in sink.rows].count("model_call") == 2


def test_falls_back_after_two_invalid_outputs() -> None:
    model = Scripted(model="local", outputs=["not json", "```json\n{}\n```"])
    fallback = Scripted(model="gem", outputs=["```json\n" + json.dumps(GOOD) + "\n```"])
    state = _run(TriageAgent(name="triage", model=model, fallback=fallback), "transfer failed")
    assert state[TRIAGE_META]["stages"] == ["primary", "retry", "fallback"]
    assert state[TRIAGE_META]["fallback"] is True and state[TRIAGE_META]["model"] == "gem"
    assert len(state[TRIAGE_META]["errors"]) == 2


def test_model_error_skips_the_retry() -> None:
    model = Scripted(model="local", outputs=[ConnectionError("down")])
    fallback = Scripted(model="gem", outputs=[json.dumps(GOOD)])
    state = _run(TriageAgent(name="triage", model=model, fallback=fallback), "x")
    assert state[TRIAGE_META]["stages"] == ["primary", "fallback"]
    assert state[TRIAGE_META]["errors"] == ["model error ConnectionError"]


def test_fine_tuned_prompt_for_primary_full_prompt_for_fallback() -> None:
    model = Scripted(model="local", outputs=[ConnectionError("down")])
    fallback = Scripted(model="gem", outputs=[json.dumps(GOOD)])
    agent = TriageAgent(name="triage", model=model, fallback=fallback, prompt="triage_ft")
    _run(agent, "x")
    assert model.requests[0].config.system_instruction == load("triage_ft")
    assert fallback.requests[0].config.system_instruction == load("triage")


def test_all_attempts_fail() -> None:
    model = Scripted(model="local", outputs=["{}", "{}"])
    fallback = Scripted(model="gem", outputs=["{}"])
    with pytest.raises(TriageFailed, match="fallback gem"):
        _run(TriageAgent(name="triage", model=model, fallback=fallback), "x")


def test_analyst_customer_id_overrides_the_model() -> None:
    model = Scripted(model="local", outputs=[json.dumps({**GOOD, "customer_id": None})])
    state = _run(TriageAgent(name="triage", model=model), "x", {CUSTOMER_ID_HINT: "CUST-902001"})
    assert state[TRIAGE]["customer_id"] == "CUST-902001"


def test_request_shape_per_backend() -> None:
    req = build_request(Scripted(model="m", outputs=[]), "text", None)
    assert req.config.temperature == 0 and req.config.max_output_tokens == 120
    assert req.config.response_json_schema == triage_json_schema()
    assert req.config.response_schema is None
    local = LiteLlm(model="openai/complaint-triage", api_base="http://x/v1", api_key="k")
    req = build_request(local, "text", None)
    assert req.config.response_schema is TriageResult
    assert "classifier" in str(req.config.system_instruction)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("nope", "not valid JSON"),
        ('{"product": "credit_card"}', "sub_product: Field required"),
        (json.dumps({**GOOD, "urgency": "urgent"}), "urgency"),
    ],
)
def test_parse_errors_are_short(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse(text)
