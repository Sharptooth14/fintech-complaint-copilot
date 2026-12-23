"""ADK Runner wiring and case execution with a timeout.

The raw complaint goes in as `temp:complaint_raw` with a neutral user message, so ADK never
stores it (docs/adk_notes.md). Session id = case id, user id = analyst id. The analyst's
preloaded semantic facts and the analyst-supplied customer id are put in the session state.
"""

from __future__ import annotations

import asyncio
from typing import Any

from google.adk.agents import BaseAgent
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService
from google.genai import types

from copilot import APP_NAME
from copilot.audit import AuditUnavailable
from copilot.callbacks import PiiBlocked
from copilot.drafter import ANALYST_FACTS, DraftInvalid
from copilot.redactor import COMPLAINT_RAW
from copilot.triage import CUSTOMER_ID_HINT, TriageFailed
from memory.service import PgVectorMemoryService

NEUTRAL_MESSAGE = "New complaint submitted for investigation."


class CaseFailed(RuntimeError):
    """The agent did not produce a draft. `reason` is safe to show and store (no PII)."""

    def __init__(self, reason: str, state: dict[str, Any]) -> None:
        super().__init__(reason)
        self.reason = reason
        self.state = state


def failure_reason(exc: BaseException, timeout_s: int) -> str:
    if isinstance(exc, TimeoutError):
        return f"timeout: no draft within {timeout_s} s"
    if isinstance(exc, PiiBlocked | TriageFailed | DraftInvalid):
        return f"{type(exc).__name__}: {exc}"
    if isinstance(exc, AuditUnavailable):
        return "audit unavailable"
    code = getattr(exc, "code", None)
    return f"agent error: {type(exc).__name__}" + (f" {code}" if code else "")


class CaseRunner:
    def __init__(
        self,
        agent: BaseAgent,
        sessions: BaseSessionService,
        memory: PgVectorMemoryService,
        timeout_s: int,
    ) -> None:
        self.sessions = sessions
        self.memory = memory
        self.timeout_s = timeout_s
        self.runner = Runner(
            app_name=APP_NAME, agent=agent, session_service=sessions, memory_service=memory
        )

    async def run(
        self, case_id: str, analyst_id: str, complaint: str, customer_id: str | None
    ) -> dict[str, Any]:
        """Run the agent; return the final session state or raise `CaseFailed`."""
        facts = await self.memory.preload_facts(analyst_id)
        await self.sessions.create_session(
            app_name=APP_NAME,
            user_id=analyst_id,
            session_id=case_id,
            state={ANALYST_FACTS: [f.fact for f in facts], CUSTOMER_ID_HINT: customer_id},
        )
        message = types.Content(role="user", parts=[types.Part(text=NEUTRAL_MESSAGE)])
        try:
            async with asyncio.timeout(self.timeout_s):
                async for _ in self.runner.run_async(
                    user_id=analyst_id,
                    session_id=case_id,
                    new_message=message,
                    state_delta={COMPLAINT_RAW: complaint},
                ):
                    pass
        except Exception as exc:
            raise CaseFailed(
                failure_reason(exc, self.timeout_s), await self._state(analyst_id, case_id)
            ) from exc
        state = await self._state(analyst_id, case_id)
        if not state.get("draft"):
            raise CaseFailed("agent finished without a draft", state)
        return state

    async def _state(self, analyst_id: str, case_id: str) -> dict[str, Any]:
        session = await self.sessions.get_session(
            app_name=APP_NAME, user_id=analyst_id, session_id=case_id
        )
        return dict(session.state) if session else {}

    async def close(self) -> None:
        await self.runner.close()
