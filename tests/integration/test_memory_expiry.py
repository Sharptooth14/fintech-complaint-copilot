"""Expiry and erasure against Postgres (P4.15)."""

import asyncio
from typing import Any

import psycopg
import pytest

from common.config import get_settings
from common.db import psycopg_dsn
from copilot.audit import MemoryAuditSink, set_audit_sink
from memory.expiry import erase_customer, expire
from memory.service import PgVectorMemoryService

PREFIX = "ITEST-EXP-"
ANALYST = "itest-expiry"
VEC = "[" + ",".join(["0.02"] * 384) + "]"


def _cleanup(owner: Any) -> None:
    owner.execute("DELETE FROM memory_episodic WHERE case_id LIKE %s", (PREFIX + "%",))
    owner.execute("DELETE FROM memory_semantic WHERE analyst_id = %s", (ANALYST,))
    owner.execute("DELETE FROM cases WHERE case_id LIKE %s", (PREFIX + "%",))


@pytest.fixture
def seeded(owner: Any):
    _cleanup(owner)
    sink = MemoryAuditSink()
    set_audit_sink(sink)
    rows = [  # suffix, customer, expired
        ("1", "CUST-998001", False),
        ("2", "CUST-998001", True),
        ("3", "CUST-998002", False),
        ("4", "CUST-998002", True),
    ]
    for suffix, cust, expired in rows:
        case_id = PREFIX + suffix
        owner.execute(
            "INSERT INTO cases (case_id, customer_id, complaint_redacted, status)"
            " VALUES (%s, %s, 'x', 'approved')",
            (case_id, cust),
        )
        owner.execute(
            "INSERT INTO memory_episodic (case_id, customer_id, product, issue, summary, outcome,"
            " embedding, expires_at) VALUES (%s, %s, 'money_transfer', 'i', 'transfer failed',"
            " 'refund_full', %s::vector, now() + %s::interval)",
            (case_id, cust, VEC, "-1 day" if expired else "30 days"),
        )
    for fact, interval in (("live fact", "30 days"), ("old fact", "-1 day")):
        owner.execute(
            "INSERT INTO memory_semantic (analyst_id, kind, fact, embedding, support_count,"
            " expires_at) VALUES (%s, 'style', %s, %s::vector, 3, now() + %s::interval)",
            (ANALYST, fact, VEC, interval),
        )
    yield sink
    set_audit_sink(None)
    _cleanup(owner)


async def _with_conn(fn: Any) -> Any:
    async with await psycopg.AsyncConnection.connect(
        psycopg_dsn(get_settings().database_url)
    ) as conn:
        return await fn(conn)


def _ids(owner: Any) -> list[str]:
    return [
        r[0]
        for r in owner.execute(
            "SELECT case_id FROM memory_episodic WHERE case_id LIKE %s ORDER BY 1", (PREFIX + "%",)
        ).fetchall()
    ]


def test_expired_rows_are_never_returned_and_are_deleted(seeded, owner: Any) -> None:
    svc = PgVectorMemoryService.from_settings()
    try:
        found = asyncio.run(svc.search_episodic("transfer failed", "money_transfer", top_k=20))
    finally:
        asyncio.run(svc.close())
    ids = {r.candidate.case_id for r in found}
    assert PREFIX + "2" not in ids and PREFIX + "4" not in ids

    counts = asyncio.run(_with_conn(expire))
    assert counts["episodic"] >= 2 and counts["semantic"] >= 1
    assert _ids(owner) == [PREFIX + "1", PREFIX + "3"]
    facts = owner.execute(
        "SELECT fact FROM memory_semantic WHERE analyst_id = %s", (ANALYST,)
    ).fetchall()
    assert facts == [("live fact",)]
    assert seeded.rows[-1]["action"] == "memory_expire"


def test_erasure_removes_all_rows_for_the_customer(seeded, owner: Any) -> None:
    n = asyncio.run(_with_conn(lambda c: erase_customer(c, "CUST-998001", actor="analyst:a1")))
    assert n == 2
    assert _ids(owner) == [PREFIX + "3", PREFIX + "4"]
    assert seeded.rows == [
        {
            "case_id": None,
            "actor": "analyst:a1",
            "action": "erasure",
            "detail": {"customer_id": "CUST-998001", "episodic_deleted": 2},
        }
    ]


def test_erasure_rolls_back_when_audit_fails(seeded, owner: Any) -> None:
    seeded.fail = True
    with pytest.raises(Exception, match="audit"):
        asyncio.run(_with_conn(lambda c: erase_customer(c, "CUST-998001", actor="analyst:a1")))
    assert _ids(owner) == [PREFIX + str(i) for i in (1, 2, 3, 4)]
