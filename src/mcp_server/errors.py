"""Structured tool errors: the agent gets ``{error_code, message}`` with ``isError: true``."""

from __future__ import annotations

import json
from enum import StrEnum

from mcp_types import CallToolResult, TextContent
from pydantic import ValidationError


class ErrorCode(StrEnum):
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    MISSING_PARAMETER = "MISSING_PARAMETER"
    UNKNOWN_QUERY = "UNKNOWN_QUERY"
    NOT_FOUND = "NOT_FOUND"
    TIMEOUT = "TIMEOUT"
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"
    AUDIT_UNAVAILABLE = "AUDIT_UNAVAILABLE"


class ToolError(Exception):
    """An anticipated tool failure. ``message`` is shown to the model, so it must hold no data."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message

    def to_payload(self) -> dict[str, str]:
        return {"error_code": self.code.value, "message": self.message}

    def to_result(self) -> CallToolResult:
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(self.to_payload()))],
            structured_content=self.to_payload(),
            is_error=True,
        )


def from_validation_error(exc: ValidationError) -> ToolError:
    """Map a Pydantic error to a ToolError, naming fields and rules but never echoing values.

    The rejected values are the caller's data (possibly a prompt-injected SQL string), so only the
    field name and the constraint are reported.
    """
    problems: list[str] = []
    code = ErrorCode.INVALID_ARGUMENT
    for err in exc.errors(include_input=False, include_url=False):
        field = ".".join(str(p) for p in err["loc"]) or "arguments"
        if err["type"] == "missing":
            code = ErrorCode.MISSING_PARAMETER
            problems.append(f"{field}: required")
        elif err["type"] == "literal_error" and field == "query_name":
            code = ErrorCode.UNKNOWN_QUERY
            problems.append(f"{field}: {err['msg']}")
        else:
            problems.append(f"{field}: {err['msg']}")
    return ToolError(code, "; ".join(problems))
