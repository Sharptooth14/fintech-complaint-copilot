"""SQL for the `cases` table and audit history (connection as the `copilot` owner)."""

from __future__ import annotations

from typing import Any

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

CASE_COLUMNS = (
    "case_id, status, analyst_id, customer_id, complaint_redacted, triage, findings, draft,"
    " postchecks, metrics, requires_senior_approval, requires_manager_approval, failure_reason,"
    " final_text, decided_by, decided_at, created_at, updated_at"
)


def _json(value: Any) -> Jsonb | None:
    return None if value is None else Jsonb(value)


class CaseStore:
    def __init__(self, pool: AsyncConnectionPool[Any]) -> None:
        self.pool = pool

    async def create(
        self, case_id: str, analyst_id: str, customer_id: str | None, complaint_redacted: str
    ) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "INSERT INTO cases (case_id, analyst_id, customer_id, complaint_redacted, status)"
                " VALUES (%s, %s, %s, %s, 'processing')",
                (case_id, analyst_id, customer_id, complaint_redacted),
            )

    async def complete(self, case_id: str, state: dict[str, Any]) -> None:
        checks = state.get("postchecks") or {}
        triage = state.get("triage") or {}
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE cases SET status = 'pending_review', triage = %s, findings = %s,"
                " draft = %s, postchecks = %s, metrics = %s, complaint_redacted = %s,"
                " customer_id = coalesce(customer_id, %s),"
                " requires_senior_approval = %s, requires_manager_approval = %s,"
                " updated_at = now() WHERE case_id = %s",
                (
                    _json(triage),
                    _json(state.get("findings")),
                    _json(state.get("draft")),
                    _json(checks),
                    _json(state.get("metrics")),
                    state.get("complaint_redacted", ""),
                    triage.get("customer_id"),
                    bool(checks.get("requires_senior_approval")),
                    bool(checks.get("requires_manager_approval")),
                    case_id,
                ),
            )

    async def fail(self, case_id: str, reason: str, state: dict[str, Any]) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE cases SET status = 'failed', failure_reason = %s, triage = %s,"
                " findings = %s, metrics = %s, updated_at = now() WHERE case_id = %s",
                (
                    reason,
                    _json(state.get("triage")),
                    _json(state.get("findings")),
                    _json(state.get("metrics")),
                    case_id,
                ),
            )

    async def get(self, case_id: str) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cur = await conn.cursor(row_factory=dict_row).execute(
                f"SELECT {CASE_COLUMNS} FROM cases WHERE case_id = %s",  # noqa: S608 - constant
                (case_id,),
            )
            row: dict[str, Any] | None = await cur.fetchone()
            return row

    @staticmethod
    async def decide(
        conn: AsyncConnection[Any],
        case_id: str,
        status: str,
        final_text: str | None,
        analyst_id: str,
    ) -> bool:
        """Set the decision if the case is still pending review. False if it was not."""
        cur = await conn.execute(
            "UPDATE cases SET status = %s, final_text = %s, decided_by = %s, decided_at = now(),"
            " updated_at = now() WHERE case_id = %s AND status = 'pending_review'",
            (status, final_text, analyst_id, case_id),
        )
        return cur.rowcount == 1

    async def audit(self, case_id: str) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            cur = await conn.cursor(row_factory=dict_row).execute(
                "SELECT id, ts, actor, action, detail FROM audit_log"
                " WHERE case_id = %s ORDER BY ts, id",
                (case_id,),
            )
            rows: list[dict[str, Any]] = await cur.fetchall()
            return rows
