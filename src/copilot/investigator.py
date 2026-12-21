"""Investigator: an LlmAgent with the MCP tools and a product-scoped `load_memory`.

Deterministic guards around the model (callbacks, not prompt rules):
- `scope_customer`: `query_transactions` always runs for the triage customer id (the analyst's,
  if given). A complaint naming another customer cannot widen the query; with no customer id the
  call is refused.
- `load_memory` answers once per case; later calls get an error.
- `tool_guard`: at most `MAX_TOOL_CALLS` calls, each audited.
The case id reaches the MCP server as the `X-Case-Id` header (session id = case id).
"""

from __future__ import annotations

import json
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.base_llm import BaseLlm
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams
from google.adk.tools.tool_context import ToolContext

from common.config import get_settings
from copilot.audit import get_audit_sink
from copilot.callbacks import (
    end_step,
    pii_guard,
    record_model_call,
    start_step,
    tool_guard,
)
from copilot.models import agent_model
from copilot.prompts import render
from copilot.redactor import COMPLAINT_REDACTED
from copilot.schemas import Findings
from copilot.triage import TRIAGE

FINDINGS = "findings"
MCP_TOOLS = ["search_policies", "query_transactions"]
_MEMORY_USED = "temp:load_memory_used"


def _triage(state: Any) -> dict[str, Any]:
    return dict(state.get(TRIAGE) or {})


def instruction(ctx: ReadonlyContext) -> str:
    triage = _triage(ctx.state)
    customer_id = triage.get("customer_id")
    if customer_id:
        rule = (
            f"The customer id is {customer_id}. Call `query_transactions` with it: start with "
            "`recent_transactions` (`days` 90), then `transaction_by_id` for a transaction the "
            "complaint or the results point to, or `disputes_for_customer` if a dispute is "
            "mentioned. Only this customer's records are available."
        )
    else:
        rule = (
            "There is no customer id. Do not call `query_transactions`; say in the assessment "
            "that transactions could not be checked."
        )
    return render(
        "investigator",
        triage=json.dumps(triage),
        complaint=str(ctx.state.get(COMPLAINT_REDACTED) or ""),
        product=str(triage.get("product", "")),
        transactions_rule=rule,
    )


async def load_memory(query: str, tool_context: ToolContext) -> dict[str, Any]:
    """Find up to 3 similar past cases for this product, with their outcomes.

    Args:
      query: A short description of the customer's problem.
    """
    from memory.service import PgVectorMemoryService

    if tool_context.state.get(_MEMORY_USED):
        return {"error": {"code": "ALREADY_USED", "message": "load_memory may be called once."}}
    tool_context.state[_MEMORY_USED] = True
    service = tool_context._invocation_context.memory_service
    if not isinstance(service, PgVectorMemoryService):
        return {"similar_cases": [], "note": "case memory is not available"}
    ranked = await service.search_episodic(
        query,
        _triage(tool_context.state).get("product"),
        exclude_case_id=tool_context.session.id,
    )
    return {
        "similar_cases": [
            {
                "case_id": r.candidate.case_id,
                "summary": r.candidate.summary,
                "outcome": r.candidate.outcome,
            }
            for r in ranked
        ]
    }


async def scope_customer(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
) -> dict[str, Any] | None:
    if tool.name != "query_transactions":
        return None
    customer_id = _triage(tool_context.state).get("customer_id")
    if not customer_id:
        await get_audit_sink().record(
            tool_context.session.id,
            tool_context.agent_name,
            "tool_blocked",
            {"tool": tool.name, "reason": "no_customer_id"},
        )
        return {
            "error": {
                "code": "NO_CUSTOMER",
                "message": "No customer id for this case; transactions cannot be queried.",
            }
        }
    if args.get("customer_id") != customer_id:
        args["customer_id"] = customer_id  # in place: ADK runs the tool with these args
    return None


def case_headers(ctx: ReadonlyContext) -> dict[str, str]:
    return {"X-Case-Id": ctx.session.id}


def build_toolset() -> McpToolset:
    s = get_settings()
    return McpToolset(
        connection_params=StreamableHTTPConnectionParams(url=s.mcp_url, timeout=10.0),
        tool_filter=MCP_TOOLS,
        header_provider=case_headers,
    )


def build_investigator(model: BaseLlm | None = None) -> LlmAgent:
    return LlmAgent(
        name="investigator",
        description="Gathers policy passages and transactions for the complaint.",
        model=model or agent_model(),
        instruction=instruction,
        include_contents="none",
        tools=[build_toolset(), load_memory],
        output_schema=Findings,
        output_key=FINDINGS,
        before_model_callback=pii_guard,
        after_model_callback=record_model_call,
        before_tool_callback=[scope_customer, tool_guard],
        before_agent_callback=start_step,
        after_agent_callback=end_step,
    )
