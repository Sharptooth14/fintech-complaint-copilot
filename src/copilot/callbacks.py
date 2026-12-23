"""Agent callbacks: PII guard, tool limit and audit, per-step metrics.

- `pii_guard` (before_model, every LLM agent): raise `PiiBlocked` if the request holds PII;
  audited as `pii_blocked`.
- `tool_guard` (before_tool, investigator): tool-call limit (`set_model_response` is free);
  one `tool_call` audit row per call, `tool_blocked` past the limit.
- `record_model_call` (after_model, every LLM agent): tokens and fallback into `metrics`;
  one `model_call` audit row.
- `start_step` / `end_step` (before/after agent): latency into `metrics`; one `agent_step` row.

The case id is the session id. Raising (rather than returning a canned response) is how a PII
hit blocks the request: the case then fails visibly instead of continuing on a fake answer.
"""

from __future__ import annotations

import json
import time
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from pydantic import BaseModel

from common.auditing import sanitize_args
from common.config import get_settings
from copilot.audit import get_audit_sink
from copilot.pii import contains_pii, find_pii
from copilot.redactor import PII_MAP

METRICS = "metrics"
FREE_TOOLS = frozenset({"set_model_response"})  # ADK's structured-output step, not a real tool
_T0 = "temp:t0:"
_TOOL_CALLS = "temp:tool_calls:"


class PiiBlocked(RuntimeError):
    """An outgoing model request contained PII. The message lists kinds, never values."""


def _case_id(ctx: CallbackContext) -> str:
    return ctx.session.id


def _bump(ctx: CallbackContext, agent: str, **inc: Any) -> None:
    """Add to `metrics[agent]` (reassigned so the state delta is recorded)."""
    metrics = {k: dict(v) for k, v in (ctx.state.get(METRICS) or {}).items()}
    row = metrics.setdefault(agent, {})
    for key, value in inc.items():
        if isinstance(value, bool):
            row[key] = row.get(key, False) or value
        else:
            row[key] = row.get(key, 0) + value
    ctx.state[METRICS] = metrics


def request_parts(llm_request: LlmRequest) -> list[tuple[str, str]]:
    """Everything the model would read, as (where, text): system instruction, text, function
    calls and results (`where` names the tool)."""
    parts: list[tuple[str, str]] = []
    si = llm_request.config.system_instruction if llm_request.config else None
    if isinstance(si, str):
        parts.append(("system_instruction", si))
    elif isinstance(si, types.Content):
        parts.extend(("system_instruction", p.text or "") for p in si.parts or [])
    for content in llm_request.contents:
        for part in content.parts or []:
            if part.text:
                parts.append((f"text:{content.role}", part.text))
            if part.function_call:
                where = f"function_call:{part.function_call.name}"
                parts.append((where, json.dumps(part.function_call.args, default=str)))
            if part.function_response:
                where = f"function_response:{part.function_response.name}"
                parts.append((where, json.dumps(part.function_response.response, default=str)))
    return parts


def request_text(llm_request: LlmRequest) -> str:
    """Everything the model would read, joined."""
    return "\n".join(text for _, text in request_parts(llm_request))


def _mask(text: str, start: int, end: int) -> str:
    return text[:start] + "".join("#" if c.isalnum() else c for c in text[start:end]) + text[end:]


def pii_locations(llm_request: LlmRequest, width: int = 40) -> list[dict[str, str]]:
    """Where pattern PII sits in a request, every match masked (letters and digits -> #):
    enough to tell a real leak from a false positive (an id that looks like a phone number)
    without repeating any value."""
    found = []
    for where, text in request_parts(llm_request):
        matches = find_pii(text)
        masked = text
        for m in matches:  # same length, so offsets stay valid
            masked = _mask(masked, m.start, m.end)
        for m in matches:
            context = masked[max(0, m.start - width) : m.end + width]
            found.append({"kind": m.kind, "where": where, "context": context})
    return found


async def pii_guard(callback_context: CallbackContext, llm_request: LlmRequest) -> None:
    kinds = contains_pii(request_text(llm_request), callback_context.state.get(PII_MAP))
    if not kinds:
        return None
    await get_audit_sink().record(
        _case_id(callback_context),
        callback_context.agent_name,
        "pii_blocked",
        {"kinds": kinds, "locations": pii_locations(llm_request)[:5]},
    )
    raise PiiBlocked(f"model request blocked: contains {', '.join(kinds)}")


async def record_model_call(callback_context: CallbackContext, llm_response: LlmResponse) -> None:
    usage = llm_response.usage_metadata
    prompt = (usage.prompt_token_count or 0) if usage else 0
    output = (
        ((usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)) if usage else 0
    )
    fallback = (llm_response.custom_metadata or {}).get("fallback_model")
    agent = callback_context.agent_name
    _bump(
        callback_context,
        agent,
        model_calls=1,
        prompt_tokens=prompt,
        output_tokens=output,
        fallback=bool(fallback),
    )
    await get_audit_sink().record(
        _case_id(callback_context),
        agent,
        "model_call",
        {
            "model": llm_response.model_version,
            "prompt_tokens": prompt,
            "output_tokens": output,
            "fallback_model": fallback,
            "error_code": llm_response.error_code,
        },
    )
    return None


async def tool_guard(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
) -> dict[str, Any] | None:
    if tool.name in FREE_TOOLS:
        return None
    agent = tool_context.agent_name
    key = _TOOL_CALLS + agent
    used = int(tool_context.state.get(key) or 0)
    limit = get_settings().max_tool_calls
    detail = {"tool": tool.name, "args": sanitize_args(args), "n": used + 1, "limit": limit}
    if used >= limit:
        await get_audit_sink().record(_case_id(tool_context), agent, "tool_blocked", detail)
        return {
            "error": {
                "code": "TOOL_LIMIT",
                "message": f"Tool-call limit ({limit}) reached. Call set_model_response now "
                "with the findings you have.",
            }
        }
    tool_context.state[key] = used + 1
    _bump(tool_context, agent, tool_calls=1)
    await get_audit_sink().record(_case_id(tool_context), agent, "tool_call", detail)
    return None


async def start_step(callback_context: CallbackContext) -> None:
    callback_context.state[_T0 + callback_context.agent_name] = time.perf_counter()
    return None


async def end_step(callback_context: CallbackContext) -> None:
    agent = callback_context.agent_name
    t0 = callback_context.state.get(_T0 + agent)
    latency_ms = round((time.perf_counter() - t0) * 1000) if t0 is not None else 0
    _bump(callback_context, agent, latency_ms=latency_ms)
    step = (callback_context.state.get(METRICS) or {}).get(agent, {})
    await get_audit_sink().record(_case_id(callback_context), agent, "agent_step", dict(step))
    return None


async def json_schema_output(callback_context: CallbackContext, llm_request: LlmRequest) -> None:
    """Send a Pydantic `output_schema` as `response_json_schema`.

    ADK puts it in `response_schema`, which the Gemini API rejects when the schema has
    `additionalProperties` (our models forbid extra fields). ADK still validates the reply
    against the Pydantic model afterwards.
    """
    schema = llm_request.config.response_schema if llm_request.config else None
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        llm_request.config.response_json_schema = schema.model_json_schema()
        llm_request.config.response_schema = None
    return None
