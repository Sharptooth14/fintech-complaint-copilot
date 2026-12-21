"""PgVectorMemoryService against the real pgvector database (P4.13)."""

import asyncio
import itertools
from collections.abc import Iterator
from typing import Any

import pytest

from memory.service import PgVectorMemoryService

PREFIX = "ITEST-MEM-"
ANALYST = "itest-analyst"

EPISODES = [
    # case suffix, product, summary, outcome, expired
    (
        "01",
        "money_transfer",
        "P2P transfer failed but the account was debited; refunded in full.",
        "refund_full",
        False,
    ),
    (
        "02",
        "money_transfer",
        "Zelle payment failed and funds were not returned for a week.",
        "refund_full",
        False,
    ),
    (
        "03",
        "money_transfer",
        "Wire transfer delayed by the receiving bank; no error found.",
        "denied",
        False,
    ),
    (
        "04",
        "money_transfer",
        "Failed transfer, money taken from account, not reversed.",
        "refund_partial",
        True,
    ),  # expired: must never be returned
    (
        "05",
        "credit_card",
        "Card transfer of balance failed and fee charged; fee refunded.",
        "refund_partial",
        False,
    ),
    (
        "06",
        "money_transfer",
        "Customer sent money to the wrong person by mistake.",
        "denied",
        False,
    ),
]


def _cleanup(owner: Any) -> None:
    owner.execute("DELETE FROM memory_episodic WHERE case_id LIKE %s", (PREFIX + "%",))
    owner.execute("DELETE FROM memory_semantic WHERE analyst_id = %s", (ANALYST,))
    owner.execute("DELETE FROM cases WHERE case_id LIKE %s", (PREFIX + "%",))


@pytest.fixture
def service(owner: Any) -> Iterator[PgVectorMemoryService]:
    _cleanup(owner)
    svc = PgVectorMemoryService.from_settings()

    async def seed() -> None:
        pool = await svc._pool()
        async with pool.connection() as conn:
            for suffix, product, summary, outcome, expired in EPISODES:
                case_id = PREFIX + suffix
                await conn.execute(
                    "INSERT INTO cases (case_id, customer_id, complaint_redacted, status)"
                    " VALUES (%s, %s, 'x', 'approved')",
                    (case_id, "CUST-999" + suffix.zfill(3)),
                )
                await svc.insert_episodic(
                    conn,
                    case_id=case_id,
                    customer_id="CUST-999" + suffix.zfill(3),
                    product=product,
                    issue="failed_transfer",
                    summary=summary,
                    outcome=outcome,
                )
                if expired:
                    await conn.execute(
                        "UPDATE memory_episodic SET expires_at = now() - interval '1 day'"
                        " WHERE case_id = %s",
                        (case_id,),
                    )

    asyncio.run(seed())
    yield svc
    asyncio.run(svc.close())
    _cleanup(owner)


def test_search_filters_product_and_expiry_and_returns_top_three(
    service: PgVectorMemoryService,
) -> None:
    top3 = asyncio.run(
        service.search_episodic(
            "my transfer failed and the money left my account", "money_transfer"
        )
    )
    assert len(top3) == 3
    # The dev database may hold real cases too: rank widely, then look at this test's rows only.
    everything = asyncio.run(
        service.search_episodic(
            "my transfer failed and the money left my account", "money_transfer", top_k=20
        )
    )
    ranked = [r for r in everything if r.candidate.case_id.startswith(PREFIX)]
    ids = [r.candidate.case_id for r in ranked]
    assert len(ids) == 4  # 01, 02, 03, 06: same product, not expired
    assert PREFIX + "04" not in ids  # expired
    assert PREFIX + "05" not in ids  # other product
    assert ids[0] in (PREFIX + "01", PREFIX + "02")
    assert all(a.score >= b.score for a, b in itertools.pairwise(ranked))
    assert all(-1 <= r.candidate.cosine <= 1 for r in ranked)


def test_search_can_exclude_the_current_case(service: PgVectorMemoryService) -> None:
    ranked = asyncio.run(
        service.search_episodic(
            "transfer failed", "money_transfer", exclude_case_id=PREFIX + "01", top_k=10
        )
    )
    assert PREFIX + "01" not in [r.candidate.case_id for r in ranked]


def test_adk_interface_never_exposes_customer_ids(service: PgVectorMemoryService) -> None:
    resp = asyncio.run(
        service.search_memory(app_name="copilot", user_id=ANALYST, query="failed transfer fee")
    )
    assert 1 <= len(resp.memories) <= 3
    dumped = resp.model_dump_json()
    assert "CUST-" not in dumped
    assert {m.custom_metadata["outcome"] for m in resp.memories} <= {
        "refund_full",
        "refund_partial",
        "denied",
        "escalated",
    }


def test_preload_facts_needs_support_two_and_extends_life(
    service: PgVectorMemoryService, owner: Any
) -> None:
    vec = "[" + ",".join(["0.01"] * 384) + "]"
    for i, support in enumerate([1, 2, 3, 2, 5, 4, 2]):
        owner.execute(
            "INSERT INTO memory_semantic (analyst_id, kind, fact, embedding, support_count,"
            " expires_at) VALUES (%s, 'style', %s, %s::vector, %s, now() + interval '1 day')",
            (ANALYST, f"fact {i}", vec, support),
        )
    owner.execute(
        "INSERT INTO memory_semantic (analyst_id, kind, fact, embedding, support_count, expires_at)"
        " VALUES (%s, 'rule', 'expired', %s::vector, 9, now() - interval '1 day')",
        (ANALYST, vec),
    )
    facts = asyncio.run(service.preload_facts(ANALYST))
    assert [f.support_count for f in facts] == [5, 4, 3, 2, 2]
    assert all(f.fact != "expired" for f in facts)
    days = owner.execute(
        "SELECT min(expires_at - now()) FROM memory_semantic WHERE id = ANY(%s)",
        ([f.id for f in facts],),
    ).fetchone()[0]
    assert days.days >= 89
    assert asyncio.run(service.preload_facts("nobody")) == []
