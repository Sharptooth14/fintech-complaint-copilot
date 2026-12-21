"""RedactorAgent inside a real ADK Runner (in-memory sessions, no model)."""

import asyncio

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from copilot.redactor import (
    COMPLAINT_RAW,
    COMPLAINT_REDACTED,
    PII_COUNTS,
    PII_MAP,
    build_redactor,
)

RAW = "SSN 123-45-6789, card 4111 1111 1111 1111, call 555-123-4567. CUST-901001 TXN-9BF36035B6."


def _run(new_text: str, state_delta: dict[str, object] | None) -> tuple[dict, list[dict]]:
    async def go() -> tuple[dict, list[dict]]:
        sessions = InMemorySessionService()
        runner = Runner(app_name="t", agent=build_redactor(), session_service=sessions)
        await sessions.create_session(app_name="t", user_id="a1", session_id="CASE-1")
        live: list[dict] = []
        msg = types.Content(role="user", parts=[types.Part(text=new_text)])
        async for ev in runner.run_async(
            user_id="a1", session_id="CASE-1", new_message=msg, state_delta=state_delta
        ):
            live.append(dict(ev.actions.state_delta))
        stored = await sessions.get_session(app_name="t", user_id="a1", session_id="CASE-1")
        assert stored is not None
        return dict(stored.state), [dict(e.actions.state_delta) for e in stored.events]

    return asyncio.run(go())


def test_raw_complaint_from_temp_state_is_redacted_and_not_persisted() -> None:
    state, stored_deltas = _run("New complaint submitted.", {COMPLAINT_RAW: RAW})
    redacted = state[COMPLAINT_REDACTED]
    assert redacted == ("SSN <SSN_1>, card <CARD_1>, call <PHONE_1>. CUST-901001 TXN-9BF36035B6.")
    assert state[PII_COUNTS] == {"CARD": 1, "PHONE": 1, "SSN": 1}
    # Neither the raw text nor the PII map is stored anywhere in the session.
    assert COMPLAINT_RAW not in state and PII_MAP not in state
    dumped = repr(state) + repr(stored_deltas)
    for secret in ("123-45-6789", "4111 1111 1111 1111", "555-123-4567"):
        assert secret not in dumped


def test_falls_back_to_user_message() -> None:
    state, _ = _run("my email is me@example.com", None)
    assert state[COMPLAINT_REDACTED] == "my email is <EMAIL_1>"
