"""Eval memory seeding (evals.memory_seed) against the real database."""

import asyncio
from typing import Any

from psycopg import AsyncConnection

from common.config import get_settings
from common.db import psycopg_dsn
from evals.memory_seed import PREFIX, insert_seeds, load_seed_cases, remove_seeds
from memory.service import PgVectorMemoryService


def test_seeds_are_back_dated_and_removed(owner: Any) -> None:
    cases = load_seed_cases()[:6]  # MT-01..05 (MT-05 expired) and CC-01

    async def go() -> None:
        svc = PgVectorMemoryService.from_settings()
        async with await AsyncConnection.connect(
            psycopg_dsn(get_settings().database_url), autocommit=True
        ) as conn:
            await remove_seeds(conn)
            await insert_seeds(conn, svc, cases)
        await svc.close()

    asyncio.run(go())
    rows = owner.execute(
        "SELECT case_id, now() - created_at, expires_at < now() FROM memory_episodic"
        " WHERE case_id LIKE %s ORDER BY case_id",
        (PREFIX + "%",),
    ).fetchall()
    assert [r[0] for r in rows] == sorted(c.case_id for c in cases)
    by_id = {c.case_id: c for c in cases}
    for case_id, age, expired in rows:
        assert abs(age.days - by_id[case_id].created_days_ago) <= 1
        assert expired == by_id[case_id].expired

    async def cleanup() -> None:
        async with await AsyncConnection.connect(
            psycopg_dsn(get_settings().database_url), autocommit=True
        ) as conn:
            await remove_seeds(conn)

    asyncio.run(cleanup())
    left = owner.execute(
        "SELECT count(*) FROM memory_episodic WHERE case_id LIKE %s", (PREFIX + "%",)
    ).fetchone()[0]
    assert left == 0
