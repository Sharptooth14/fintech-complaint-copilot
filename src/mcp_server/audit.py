"""One ``audit_log`` row per tool call, written as ``copilot_audit`` (INSERT on audit_log only).

Fail closed: if the row cannot be written, the caller gets ``AUDIT_UNAVAILABLE`` and no data.
"""

from __future__ import annotations

import logging
from typing import Any

import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from mcp_server.errors import ErrorCode, ToolError

ACTOR = "mcp:copilot-tools"
ACTION = "tool_call"
MAX_ARG_CHARS = 500

INSERT_AUDIT = (
    "INSERT INTO audit_log (case_id, actor, action, detail)"
    " VALUES (%(case_id)s, %(actor)s, %(action)s, %(detail)s)"
)

log = logging.getLogger(__name__)


def sanitize_args(args: dict[str, Any]) -> dict[str, Any]:
    """Arguments as received (maybe invalid or hostile), minus case_id, sized for a log row."""
    return {k: _clip(v) for k, v in list(args.items())[:20] if k != "case_id"}


def _clip(value: Any) -> Any:
    if isinstance(value, str):
        # Postgres JSONB rejects NUL; long strings are cut so a hostile call cannot bloat the log.
        value = value.replace("\x00", "")
        return value if len(value) <= MAX_ARG_CHARS else value[:MAX_ARG_CHARS] + "…"
    if value is None or isinstance(value, bool | int | float):
        return value
    return _clip(repr(value))


def build_detail(
    tool: str,
    args: dict[str, Any],
    *,
    row_count: int | None,
    latency_ms: int,
    error_code: str | None,
) -> dict[str, Any]:
    return {
        "tool": tool,
        "args": sanitize_args(args),
        "row_count": row_count,
        "latency_ms": latency_ms,
        "error_code": error_code,
    }


class AuditLogger:
    def __init__(self, pool: AsyncConnectionPool[Any]) -> None:
        self.pool = pool

    async def record(self, case_id: str | None, detail: dict[str, Any]) -> None:
        params = {"case_id": case_id, "actor": ACTOR, "action": ACTION, "detail": Jsonb(detail)}
        try:
            async with self.pool.connection(timeout=5) as conn:
                await conn.execute(INSERT_AUDIT, params)
        except (PoolTimeout, psycopg.Error) as exc:
            log.error("audit insert failed: %s", type(exc).__name__)
            raise ToolError(ErrorCode.AUDIT_UNAVAILABLE, "audit log unavailable") from exc
