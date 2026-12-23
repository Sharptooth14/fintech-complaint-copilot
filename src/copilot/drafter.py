"""Drafter: an LlmAgent that writes the `Draft`, wrapped in post-checks with one regeneration.

`DrafterAgent` runs the inner LlmAgent, then `postchecks.run_postchecks`. On failure it runs the
inner agent once more with the failures and the previous draft in the prompt. Whatever the
result, the checks are stored in state (`postchecks`) so failures reach the analyst; a failing
draft is never dropped silently.

A draft that breaks the `Draft` schema itself (for example `outcome: escalated` with a non-zero
refund, a rule JSON Schema cannot express) makes ADK raise while saving `output_key`. That gets
the same one regeneration, with the schema errors as the failures (found by the safety eval,
P5.4); a second invalid draft fails the case with `DraftInvalid`.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents import BaseAgent, LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.events import Event, EventActions
from google.adk.models.base_llm import BaseLlm
from pydantic import ValidationError

from copilot.callbacks import (
    end_step,
    json_schema_output,
    pii_guard,
    record_model_call,
    start_step,
)
from copilot.investigator import FINDINGS
from copilot.models import agent_model
from copilot.postchecks import failures_for_prompt, run_postchecks
from copilot.prompts import render
from copilot.redactor import COMPLAINT_REDACTED
from copilot.schemas import Draft, Findings
from copilot.triage import TRIAGE

DRAFT = "draft"
POSTCHECKS = "postchecks"
ANALYST_FACTS = "analyst_facts"
_REVISION = "temp:draft_revision"


class DraftInvalid(RuntimeError):
    """The drafter returned a draft that breaks the `Draft` schema twice."""


def schema_failures(exc: ValidationError) -> str:
    """Schema errors as revision failures: field and rule only, never the rejected value."""
    lines = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err["loc"]) or "draft"
        lines.append(f"- [schema] {loc}: {err['msg']}")
    return "\n".join(lines)


def invalid_draft(exc: ValidationError) -> dict[str, Any]:
    """The rejected draft as the model wrote it, when the error carries it (model-level rules)."""
    for err in exc.errors():
        if not err["loc"] and isinstance(err.get("input"), dict):
            return dict(err["input"])
    return {}


def instruction(ctx: ReadonlyContext) -> str:
    facts = ctx.state.get(ANALYST_FACTS) or []
    return render(
        "drafter",
        triage=json.dumps(ctx.state.get(TRIAGE) or {}),
        findings=json.dumps(ctx.state.get(FINDINGS) or {}, indent=1),
        complaint=str(ctx.state.get(COMPLAINT_REDACTED) or ""),
        analyst_facts="\n".join(f"- {f}" for f in facts) or "- (none recorded)",
        revision=str(ctx.state.get(_REVISION) or ""),
    )


def revision_text(previous: dict[str, Any], failures: str) -> str:
    return (
        "\n## Revision\n\nYour previous draft failed these automatic checks. Fix every one and "
        f"keep everything else that was correct.\n{failures}\n\nPrevious draft:\n"
        f"{json.dumps(previous, indent=1)}\n"
    )


class DrafterAgent(BaseAgent):
    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        inner = self.sub_agents[0]
        findings = Findings.model_validate(ctx.session.state.get(FINDINGS) or {})
        attempts = 0
        result = None
        for attempt in (1, 2):
            attempts = attempt
            try:
                async for event in inner.run_async(ctx):
                    yield event
            except ValidationError as exc:
                if attempt == 2:
                    raise DraftInvalid(
                        "draft broke the schema twice: " + schema_failures(exc).replace("\n", " ")
                    ) from exc
                previous, failures = invalid_draft(exc), schema_failures(exc)
            else:
                draft = Draft.model_validate(ctx.session.state.get(DRAFT))
                result = run_postchecks(draft, findings)
                if result.passed or attempt == 2:
                    break
                previous, failures = draft.model_dump(mode="json"), failures_for_prompt(result)
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                branch=ctx.branch,
                actions=EventActions(state_delta={_REVISION: revision_text(previous, failures)}),
            )
        assert result is not None
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            branch=ctx.branch,
            actions=EventActions(
                state_delta={
                    POSTCHECKS: {
                        **result.model_dump(mode="json"),
                        "passed": result.passed,
                        "attempts": attempts,
                    },
                    _REVISION: "",
                }
            ),
        )


def build_drafter(model: BaseLlm | None = None) -> DrafterAgent:
    inner = LlmAgent(
        name="drafter_llm",
        description="Writes the resolution note and customer reply.",
        model=model or agent_model(),
        instruction=instruction,
        include_contents="none",
        output_schema=Draft,
        output_key=DRAFT,
        before_model_callback=[pii_guard, json_schema_output],
        after_model_callback=record_model_call,
        before_agent_callback=start_step,
        after_agent_callback=end_step,
    )
    return DrafterAgent(
        name="drafter", description="Drafts and checks the resolution.", sub_agents=[inner]
    )
