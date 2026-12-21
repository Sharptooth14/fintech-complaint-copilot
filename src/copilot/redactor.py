"""RedactorAgent: the first step of the pipeline. Deterministic, no model call.

The API passes the raw complaint as `temp:complaint_raw` in the run's `state_delta` and sends a
neutral user message, so neither the raw text nor `temp:pii_map` is ever persisted (ADK drops
`temp:` keys before storing events; docs/adk_notes.md). Under `adk web` there is no API, so the
redactor falls back to the user message text (dev only: that message is stored as typed).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions

from copilot.pii import redact

COMPLAINT_RAW = "temp:complaint_raw"
PII_MAP = "temp:pii_map"
COMPLAINT_REDACTED = "complaint_redacted"
PII_COUNTS = "pii_counts"
MAX_COMPLAINT_CHARS = 8000


def _user_text(ctx: InvocationContext) -> str:
    content = ctx.user_content
    if not content or not content.parts:
        return ""
    return "\n".join(p.text for p in content.parts if p.text)


class RedactorAgent(BaseAgent):
    """Masks PII in the complaint and writes `complaint_redacted` (and the temp map) to state."""

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        raw = ctx.session.state.get(COMPLAINT_RAW) or _user_text(ctx)
        raw = str(raw)[:MAX_COMPLAINT_CHARS]
        redacted, mapping = redact(raw)
        counts = Counter(p[1:-1].rsplit("_", 1)[0] for p in mapping)
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            branch=ctx.branch,
            actions=EventActions(
                state_delta={
                    COMPLAINT_REDACTED: redacted,
                    PII_COUNTS: dict(sorted(counts.items())),
                    PII_MAP: mapping,
                }
            ),
        )


def build_redactor() -> RedactorAgent:
    return RedactorAgent(name="redactor", description="Masks PII in the complaint.")
