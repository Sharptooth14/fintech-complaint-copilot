"""Memory writer against pgvector: merge rule and the support >= 2 gate (P4.14)."""

import asyncio
from typing import Any

import pytest

from memory.service import PgVectorMemoryService
from memory.writer import CandidateFact, MemoryWrite, apply_memory

PREFIX = "ITEST-WR-"
ANALYST = "itest-writer"


def _cleanup(owner: Any) -> None:
    owner.execute("DELETE FROM memory_episodic WHERE case_id LIKE %s", (PREFIX + "%",))
    owner.execute("DELETE FROM memory_semantic WHERE analyst_id = %s", (ANALYST,))
    owner.execute("DELETE FROM cases WHERE case_id LIKE %s", (PREFIX + "%",))


@pytest.fixture
def svc(owner: Any):
    _cleanup(owner)
    for i in (1, 2, 3):
        owner.execute(
            "INSERT INTO cases (case_id, complaint_redacted, status) VALUES (%s, 'x', 'edited')",
            (f"{PREFIX}{i}",),
        )
    s = PgVectorMemoryService.from_settings()
    yield s
    asyncio.run(s.close())
    _cleanup(owner)


def _write(svc: PgVectorMemoryService, case: str, facts: list[tuple[str, str]]) -> dict[str, int]:
    write = MemoryWrite(
        case_id=PREFIX + case,
        analyst_id=ANALYST,
        customer_id="CUST-999001",
        product="money_transfer",
        issue="failed_transfer",
        outcome="refund_full",
        summary=f"Case {case}: failed P2P transfer refunded.",
        facts=[
            (CandidateFact(kind=k, fact=f), svc.embed_passage(f))  # type: ignore[arg-type]
            for k, f in facts
        ],
    )

    async def go() -> dict[str, int]:
        pool = await svc._pool()
        async with pool.connection() as conn:
            return await apply_memory(conn, svc, write)

    return asyncio.run(go())


def test_one_edit_never_reaches_prompts_and_a_repeat_does(
    svc: PgVectorMemoryService, owner
) -> None:
    fact = ("rule", "Always state the date the provisional credit will post.")
    assert _write(svc, "1", [fact]) == {"episodic": 1, "facts_merged": 0, "facts_inserted": 1}
    assert asyncio.run(svc.preload_facts(ANALYST)) == []

    # The same preference, worded slightly differently, from another case merges (> 0.92).
    again = ("rule", "Always state the date when the provisional credit will post.")
    assert _write(svc, "2", [again]) == {"episodic": 1, "facts_merged": 1, "facts_inserted": 0}
    facts = asyncio.run(svc.preload_facts(ANALYST))
    assert [(f.fact, f.support_count) for f in facts] == [(fact[1], 2)]
    sources = owner.execute(
        "SELECT source_cases FROM memory_semantic WHERE analyst_id = %s", (ANALYST,)
    ).fetchone()[0]
    assert sources == [PREFIX + "1", PREFIX + "2"]

    # A different preference stays separate.
    other = ("style", "Avoid the word unfortunately.")
    assert _write(svc, "3", [other])["facts_inserted"] == 1
    n = owner.execute(
        "SELECT count(*) FROM memory_semantic WHERE analyst_id = %s", (ANALYST,)
    ).fetchone()[0]
    assert n == 2
    eps = owner.execute(
        "SELECT count(*) FROM memory_episodic WHERE case_id LIKE %s", (PREFIX + "%",)
    ).fetchone()[0]
    assert eps == 3
