"""TriageAgent: classify the redacted complaint into a `TriageResult`.

Attempts, in order: the triage model; the same model again with the validation error appended;
the Gemini fallback (`triage_fallback_model`, the MLflow gateway route once Phase 7 exists).
Every attempt goes through the same PII guard and audit callbacks as the LLM agents.

A customer id supplied by the analyst (`customer_id_hint` in state, set by the API) overrides the
one the model read from the complaint: it is trusted input, the complaint is not.
"""

from __future__ import annotations

import asyncio
import json
import re
import weakref
from collections.abc import AsyncGenerator
from dataclasses import dataclass

from google.adk.agents import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.models.base_llm import BaseLlm
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import ValidationError

from copilot.audit import AuditUnavailable
from copilot.callbacks import PiiBlocked, end_step, pii_guard, record_model_call, start_step
from copilot.prompts import complaint_block, load
from copilot.redactor import COMPLAINT_REDACTED
from copilot.schemas import TriageResult, triage_json_schema

TRIAGE = "triage"
TRIAGE_META = "triage_meta"
CUSTOMER_ID_HINT = "customer_id_hint"
MAX_OUTPUT_TOKENS = 120

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


# One case at a time through the triage model (the local server has a single slot); other agents
# of concurrent cases still run in parallel. One lock per event loop.
_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)


def triage_lock() -> asyncio.Lock:
    return _LOCKS.setdefault(asyncio.get_running_loop(), asyncio.Lock())


class TriageFailed(RuntimeError):
    """No attempt produced a valid `TriageResult`."""


@dataclass
class Attempt:
    stage: str  # "primary", "retry" (same model, error appended) or "fallback"
    model: str
    error: str | None


def _schema_config(model: BaseLlm) -> dict[str, object]:
    """Gemini takes full JSON Schema via `response_json_schema` (its `response_schema` rejects
    `additionalProperties`); LiteLLM only reads `response_schema` and builds a strict
    `json_schema` response_format for the OpenAI-compatible server from the Pydantic class."""
    if isinstance(model, LiteLlm):
        return {"response_schema": TriageResult}
    return {"response_json_schema": triage_json_schema()}


def build_request(
    model: BaseLlm, complaint: str, retry: tuple[str, str] | None, prompt: str = "triage"
) -> LlmRequest:
    contents = [types.Content(role="user", parts=[types.Part(text=complaint_block(complaint))])]
    if retry is not None:
        previous, error = retry
        contents += [
            types.Content(role="model", parts=[types.Part(text=previous)]),
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=f"That output was invalid: {error}\n"
                        "Return only the corrected JSON object."
                    )
                ],
            ),
        ]
    return LlmRequest(
        model=model.model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=load(prompt),
            temperature=0,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            response_mime_type="application/json",
            **_schema_config(model),
        ),
    )


def response_text(responses: list[LlmResponse]) -> str:
    return "".join(
        p.text
        for r in responses
        if r.content
        for p in r.content.parts or []
        if p.text and not p.thought
    )


def parse(text: str) -> TriageResult:
    """JSON object -> TriageResult. Raises ValueError with a short, value-free message."""
    cleaned = _FENCE.sub("", text.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"not valid JSON ({exc.msg} at char {exc.pos})") from exc
    try:
        return TriageResult.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(x) for x in e['loc']) or 'object'}: {e['msg']}" for e in exc.errors()
        )
        raise ValueError(problems) from exc


def _model_error(exc: Exception) -> str:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return f"model error {type(exc).__name__}" + (f" {code}" if code else "")


class TriageAgent(BaseAgent):
    model: BaseLlm
    fallback: BaseLlm | None = None
    # System prompt of the primary model: "triage" (full, with the label lists) or "triage_ft"
    # for the fine-tuned model, which learned the labels. The fallback always gets "triage".
    prompt: str = "triage"

    async def _call(self, cb: CallbackContext, request: LlmRequest, model: BaseLlm) -> str:
        await pii_guard(cb, request)
        responses = [r async for r in model.generate_content_async(request)]
        if responses:
            await record_model_call(cb, responses[-1])
        return response_text(responses)

    async def classify(
        self, cb: CallbackContext, complaint: str
    ) -> tuple[TriageResult, list[Attempt]]:
        attempts: list[Attempt] = []
        stages: list[tuple[str, BaseLlm]] = [("primary", self.model), ("retry", self.model)]
        if self.fallback is not None:
            stages.append(("fallback", self.fallback))
        feedback: tuple[str, str] | None = None
        for stage, model in stages:
            if stage == "retry" and feedback is None:
                continue  # the model itself failed; retrying it with feedback is pointless
            prompt = "triage" if stage == "fallback" else self.prompt
            request = build_request(
                model, complaint, feedback if stage == "retry" else None, prompt
            )
            try:
                text = await self._call(cb, request, model)
            except (PiiBlocked, AuditUnavailable):
                raise
            except Exception as exc:  # model unreachable, overloaded, timed out
                attempts.append(Attempt(stage, model.model, _model_error(exc)))
                feedback = None
                continue
            try:
                result = parse(text)
            except ValueError as exc:
                attempts.append(Attempt(stage, model.model, str(exc)))
                feedback = (text, str(exc))
                continue
            attempts.append(Attempt(stage, model.model, None))
            return result, attempts
        raise TriageFailed("; ".join(f"{a.stage} {a.model}: {a.error}" for a in attempts))

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        actions = EventActions()
        cb = CallbackContext(ctx, event_actions=actions)
        await start_step(cb)
        complaint = str(ctx.session.state.get(COMPLAINT_REDACTED) or "")
        async with triage_lock():
            result, attempts = await self.classify(cb, complaint)
        hint = ctx.session.state.get(CUSTOMER_ID_HINT)
        if hint:
            result = result.model_copy(update={"customer_id": hint})
        cb.state[TRIAGE] = result.model_dump(mode="json")
        cb.state[TRIAGE_META] = {
            "attempts": len(attempts),
            "stages": [a.stage for a in attempts],
            "model": attempts[-1].model,
            "fallback": attempts[-1].stage == "fallback",
            "errors": [a.error for a in attempts if a.error],
        }
        await end_step(cb)
        yield Event(
            author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch, actions=actions
        )


def build_triage() -> TriageAgent:
    from common.config import get_settings
    from copilot.models import triage_fallback_model, triage_model

    return TriageAgent(
        name="triage",
        description="Classifies the complaint.",
        model=triage_model(),
        fallback=triage_fallback_model(),
        prompt=get_settings().triage_prompt,
    )
