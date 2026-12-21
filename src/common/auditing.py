"""Shared helpers for audit rows (MCP server and agent)."""

from __future__ import annotations

from typing import Any

MAX_ARG_CHARS = 500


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
