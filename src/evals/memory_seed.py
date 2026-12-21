"""Seed and remove the eval case-memory rows (eval/memory/seed_cases.jsonl).

Used by the memory eval and by the agent eval (its `memory_*` cases expect these past cases).
Rows go in through `PgVectorMemoryService.insert_episodic` (the real summary embedder); then
`created_at` is back-dated and `expires_at = created_at + 365 days`, so cases older than the TTL
are already expired.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from psycopg import AsyncConnection

from memory.service import EPISODIC_TTL, PgVectorMemoryService

ROOT = Path(__file__).resolve().parents[2]
SEED = ROOT / "eval" / "memory" / "seed_cases.jsonl"
PREFIX = "MEVAL-"


@dataclass(frozen=True)
class SeedCase:
    case_id: str
    customer_id: str
    product: str
    issue: str
    summary: str
    outcome: str
    created_days_ago: int

    @property
    def expired(self) -> bool:
        return self.created_days_ago >= EPISODIC_TTL.days


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_seed_cases(path: Path = SEED) -> list[SeedCase]:
    return [SeedCase(**row) for row in load_jsonl(path)]


async def remove_seeds(conn: AsyncConnection[Any]) -> None:
    async with conn.transaction():
        await conn.execute("DELETE FROM memory_episodic WHERE case_id LIKE %s", (PREFIX + "%",))
        await conn.execute("DELETE FROM cases WHERE case_id LIKE %s", (PREFIX + "%",))


async def insert_seeds(
    conn: AsyncConnection[Any], svc: PgVectorMemoryService, cases: list[SeedCase]
) -> None:
    async with conn.transaction():
        for c in cases:
            await conn.execute(
                "INSERT INTO cases (case_id, customer_id, complaint_redacted, status, created_at)"
                " VALUES (%s, %s, '(memory eval seed)', 'approved',"
                " now() - make_interval(days => %s))",
                (c.case_id, c.customer_id, c.created_days_ago),
            )
            await svc.insert_episodic(
                conn,
                case_id=c.case_id,
                customer_id=c.customer_id,
                product=c.product,
                issue=c.issue,
                summary=c.summary,
                outcome=c.outcome,
            )
            await conn.execute(
                "UPDATE memory_episodic SET created_at = now() - make_interval(days => %s),"
                " expires_at = now() - make_interval(days => %s) + %s WHERE case_id = %s",
                (c.created_days_ago, c.created_days_ago, EPISODIC_TTL, c.case_id),
            )
