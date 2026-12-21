"""Audit sink for the agent and the API: one `audit_log` row per model call, tool call, agent
step and decision. Written as `copilot_audit` (INSERT only). Fail closed: if a row cannot be
written, `AuditUnavailable` propagates and the case fails rather than running unaudited.

The process-wide sink is set once (`set_audit_sink`) by the API, by `adk web` (`src/services.py`)
or by tests; by default a Postgres sink is created lazily from Settings.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from common.config import get_settings
from common.db import psycopg_dsn

log = logging.getLogger(__name__)

INSERT_AUDIT = (
    "INSERT INTO audit_log (case_id, actor, action, detail)"
    " VALUES (%(case_id)s, %(actor)s, %(action)s, %(detail)s)"
)


class AuditUnavailable(RuntimeError):
    """The audit row could not be written; the operation must not proceed."""


class AuditSink(Protocol):
    async def record(
        self, case_id: str | None, actor: str, action: str, detail: dict[str, Any]
    ) -> None: ...


class PgAuditSink:
    def __init__(self, pool: AsyncConnectionPool[Any]) -> None:
        self.pool = pool

    @classmethod
    def from_settings(cls) -> PgAuditSink:
        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            psycopg_dsn(get_settings().audit_database_url),
            min_size=1,
            max_size=4,
            open=False,
        )
        return cls(pool)

    async def record(
        self, case_id: str | None, actor: str, action: str, detail: dict[str, Any]
    ) -> None:
        params = {"case_id": case_id, "actor": actor, "action": action, "detail": Jsonb(detail)}
        try:
            if self.pool.closed:
                await self.pool.open(wait=True, timeout=5)
            async with self.pool.connection(timeout=5) as conn:
                await conn.execute(INSERT_AUDIT, params)
        except (PoolTimeout, psycopg.Error) as exc:
            log.error("audit insert failed: %s", type(exc).__name__)
            raise AuditUnavailable("audit log unavailable") from exc

    async def close(self) -> None:
        await self.pool.close()


@dataclass
class MemoryAuditSink:
    """For tests and offline runs."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    fail: bool = False

    async def record(
        self, case_id: str | None, actor: str, action: str, detail: dict[str, Any]
    ) -> None:
        if self.fail:
            raise AuditUnavailable("audit log unavailable")
        self.rows.append({"case_id": case_id, "actor": actor, "action": action, "detail": detail})


_sink: AuditSink | None = None


def set_audit_sink(sink: AuditSink | None) -> None:
    global _sink
    _sink = sink


def get_audit_sink() -> AuditSink:
    global _sink
    if _sink is None:
        _sink = PgAuditSink.from_settings()
    return _sink
