"""Callbacks inside a real ADK Runner with a scripted model (P4.10)."""

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel, Field

from copilot.audit import AuditUnavailable, MemoryAuditSink, set_audit_sink
from copilot.callbacks import (
    METRICS,
    PiiBlocked,
    end_step,
    pii_guard,
    record_model_call,
    start_step,
    tool_guard,
)
from copilot.redactor import PII_MAP


class Out(BaseModel):
    answer: str


class Scripted(BaseLlm):
    """Calls `lookup` `n_lookups` times, then set_model_response."""

    n_lookups: int = 0
    calls: list[int] = Field(default_factory=list)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        done = sum(1 for c in llm_request.contents for p in c.parts or [] if p.function_response)
        self.calls.append(done)
        if done < self.n_lookups:
            call = types.FunctionCall(name="lookup", args={"q": f"q{done}"})
        else:
            call = types.FunctionCall(name="set_model_response", args={"answer": "ok"})
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(function_call=call)]),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=100, candidates_token_count=10
            ),
        )


EXECUTED: list[str] = []


def lookup(q: str) -> dict[str, Any]:
    """Look something up."""
    EXECUTED.append(q)
    return {"q": q}


def _agent(model: Scripted, instruction: str) -> LlmAgent:
    return LlmAgent(
        name="investigator",
        model=model,
        instruction=instruction,
        include_contents="none",
        tools=[lookup],
        output_schema=Out,
        output_key="out",
        before_model_callback=pii_guard,
        after_model_callback=record_model_call,
        before_tool_callback=tool_guard,
        before_agent_callback=start_step,
        after_agent_callback=end_step,
    )


def _run(agent: LlmAgent, state: dict[str, Any] | None = None) -> dict[str, Any]:
    async def go() -> dict[str, Any]:
        sessions = InMemorySessionService()
        runner = Runner(app_name="t", agent=agent, session_service=sessions)
        await sessions.create_session(app_name="t", user_id="a1", session_id="CASE-T1")
        msg = types.Content(role="user", parts=[types.Part(text="go")])
        async for _ in runner.run_async(
            user_id="a1", session_id="CASE-T1", new_message=msg, state_delta=state
        ):
            pass
        s = await sessions.get_session(app_name="t", user_id="a1", session_id="CASE-T1")
        assert s is not None
        return dict(s.state)

    return asyncio.run(go())


@pytest.fixture
def sink() -> MemoryAuditSink:
    EXECUTED.clear()
    s = MemoryAuditSink()
    set_audit_sink(s)
    yield s
    set_audit_sink(None)


def test_pii_pattern_blocks_before_the_model_is_called(sink: MemoryAuditSink) -> None:
    model = Scripted(model="fake")
    with pytest.raises(PiiBlocked, match="SSN") as exc:
        _run(_agent(model, "Customer SSN 123-45-6789"))
    assert "123-45-6789" not in str(exc.value)
    assert model.calls == []
    (row,) = [r for r in sink.rows if r["action"] == "pii_blocked"]
    assert (row["case_id"], row["actor"]) == ("CASE-T1", "investigator")
    assert row["detail"]["kinds"] == ["SSN"]
    (loc,) = row["detail"]["locations"]
    assert (loc["kind"], loc["where"]) == ("SSN", "system_instruction")
    assert loc["context"].startswith("Customer SSN ###-##-####")


def test_block_locations_mask_every_value_in_the_context(sink: MemoryAuditSink) -> None:
    text = "SSN 123-45-6789 phone 415-555-0199 thanks"
    with pytest.raises(PiiBlocked):
        _run(_agent(Scripted(model="fake"), text))
    (row,) = [r for r in sink.rows if r["action"] == "pii_blocked"]
    contexts = " ".join(loc["context"] for loc in row["detail"]["locations"])
    assert {loc["kind"] for loc in row["detail"]["locations"]} == {"SSN", "PHONE"}
    assert "123-45-6789" not in contexts and "415-555-0199" not in contexts
    assert "###-##-#### phone ###-###-####" in contexts


def test_known_original_value_is_blocked_even_without_a_pattern(sink: MemoryAuditSink) -> None:
    model = Scripted(model="fake")
    with pytest.raises(PiiBlocked, match="ACCOUNT"):
        _run(_agent(model, "ref 99887766"), {PII_MAP: {"<ACCOUNT_1>": "99887766"}})
    assert model.calls == []


def test_clean_request_runs_and_records_metrics(sink: MemoryAuditSink) -> None:
    state = _run(_agent(Scripted(model="fake", n_lookups=2), "Complaint: <SSN_1> CUST-901001"))
    assert state["out"] == {"answer": "ok"}
    m = state[METRICS]["investigator"]
    assert (m["model_calls"], m["tool_calls"], m["prompt_tokens"], m["output_tokens"]) == (
        3,
        2,
        300,
        30,
    )
    assert m["fallback"] is False and m["latency_ms"] >= 0
    actions = [r["action"] for r in sink.rows]
    assert actions.count("model_call") == 3
    assert actions.count("tool_call") == 2  # set_model_response is not counted or audited
    assert actions[-1] == "agent_step"
    assert all(r["case_id"] == "CASE-T1" for r in sink.rows)
    first_tool = next(r for r in sink.rows if r["action"] == "tool_call")
    assert first_tool["detail"] == {"tool": "lookup", "args": {"q": "q0"}, "n": 1, "limit": 6}


def test_tool_limit_blocks_the_seventh_call(sink: MemoryAuditSink) -> None:
    state = _run(_agent(Scripted(model="fake", n_lookups=8), "go"))
    expected = [f"q{i}" for i in range(6)]
    assert expected == EXECUTED
    actions = [r["action"] for r in sink.rows]
    assert actions.count("tool_call") == 6 and actions.count("tool_blocked") == 2
    assert state[METRICS]["investigator"]["tool_calls"] == 6
    assert state["out"] == {"answer": "ok"}


def test_audit_failure_stops_the_run(sink: MemoryAuditSink) -> None:
    sink.fail = True
    with pytest.raises(AuditUnavailable):
        _run(_agent(Scripted(model="fake", n_lookups=1), "go"))
    assert EXECUTED == []
